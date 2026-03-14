"""Wave-encoded KV cache — length-independent sequence memory.

Standard KV cache: O(layers × seq × heads × dim)
Wave KV cache:     O(layers × heads × n_waves)

The key insight: K and V values across positions form continuous
functions of position. We represent them as wave interference fields
that can be sampled at any position, just like VHGT represents
weights as wave fields sampled by RT cores.

Architecture:
1. Each layer/head maintains a wave field for K and V
2. New tokens update the wave field via a learned projection
3. Reconstruction samples the wave field at desired positions
4. Recent tokens kept in an exact sliding window for quality

Memory comparison (48-layer, 25-head, 1024-token context):
  Standard: 48 × 25 × 1024 × 64 × 2 (K+V) × 2 bytes = 314 MB
  Wave:     48 × 25 × 128 (waves) × 3 (f,a,p) × 2 (K+V) × 4 bytes = 4.4 MB
  + Window: 48 × 25 × 64 (recent) × 64 × 2 × 2 bytes = 19.7 MB
  Total:    24 MB  (13x compression)
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class WaveFieldKV(nn.Module):
    """Single wave field representing K or V across sequence positions.

    Learnable wave parameters encode the history of K/V values.
    Each new token updates the field via a low-rank projection.
    Reconstruction samples the field at query positions.

    Args:
        head_dim: Dimension per attention head.
        n_waves: Number of wave components.
        max_seq_len: Maximum sequence length for position normalization.
    """

    def __init__(self, head_dim: int, n_waves: int = 128, max_seq_len: int = 8192):
        super().__init__()
        self.head_dim = head_dim
        self.n_waves = n_waves
        self.max_seq_len = max_seq_len

        # Wave parameters: encode the K or V history
        # These are STATE, not model parameters — they change with each token
        self.register_buffer("freqs", torch.zeros(n_waves))
        self.register_buffer("amps", torch.zeros(n_waves))
        self.register_buffer("phases", torch.zeros(n_waves))

        # Learned projections (these ARE model parameters)
        # Encode: map K/V vector to wave parameter updates
        self.encode_proj = nn.Linear(head_dim, n_waves * 3, bias=False)

        # Decode: map wave field samples to K/V vectors
        self.decode_proj = nn.Linear(n_waves, head_dim, bias=False)

        # Learnable base frequencies for position encoding
        self.base_freqs = nn.Parameter(
            torch.linspace(0.1, 10.0, n_waves)
        )

        # Exponential moving average rate for wave updates
        self.register_buffer("update_rate", torch.tensor(0.1))
        self.register_buffer("n_updates", torch.tensor(0, dtype=torch.long))

    def reset(self):
        """Clear the wave field state."""
        self.freqs.zero_()
        self.amps.zero_()
        self.phases.zero_()
        self.n_updates.zero_()

    def update(self, kv_vector: torch.Tensor, position: int):
        """Incorporate a new K or V vector into the wave field.

        Args:
            kv_vector: New K or V vector [head_dim].
            position: Absolute sequence position.
        """
        # Encode the K/V vector into wave parameter deltas
        deltas = self.encode_proj(kv_vector)  # [n_waves * 3]
        d_freq, d_amp, d_phase = deltas.chunk(3, dim=-1)

        # Position-dependent modulation
        pos_norm = position / self.max_seq_len
        pos_signal = torch.sin(self.base_freqs * pos_norm * 2 * math.pi)

        # EMA update of wave parameters
        alpha = self.update_rate
        self.freqs = (1 - alpha) * self.freqs + alpha * (d_freq * pos_signal)
        self.amps = (1 - alpha) * self.amps + alpha * d_amp.abs()
        self.phases = (1 - alpha) * self.phases + alpha * d_phase

        self.n_updates += 1

    def update_batch(self, kv_vectors: torch.Tensor, positions: torch.Tensor):
        """Incorporate a batch of K or V vectors.

        Args:
            kv_vectors: New K/V vectors [seq_len, head_dim].
            positions: Absolute positions [seq_len].
        """
        # Encode all vectors at once
        deltas = self.encode_proj(kv_vectors)  # [seq_len, n_waves * 3]
        d_freq, d_amp, d_phase = deltas.chunk(3, dim=-1)

        # Position-dependent modulation for each position
        pos_norm = positions.float().unsqueeze(-1) / self.max_seq_len  # [seq, 1]
        pos_signal = torch.sin(self.base_freqs.unsqueeze(0) * pos_norm * 2 * math.pi)  # [seq, n_waves]

        # Cumulative EMA update
        alpha = self.update_rate
        for i in range(kv_vectors.shape[0]):
            self.freqs = (1 - alpha) * self.freqs + alpha * (d_freq[i] * pos_signal[i])
            self.amps = (1 - alpha) * self.amps + alpha * d_amp[i].abs()
            self.phases = (1 - alpha) * self.phases + alpha * d_phase[i]

        self.n_updates += kv_vectors.shape[0]

    def reconstruct(self, positions: torch.Tensor) -> torch.Tensor:
        """Reconstruct K or V vectors at given positions.

        Args:
            positions: Sequence positions to reconstruct [n_positions].

        Returns:
            Reconstructed vectors [n_positions, head_dim].
        """
        # Sample wave field at each position
        pos_norm = positions.float().unsqueeze(-1) / self.max_seq_len  # [n_pos, 1]

        # Wave interference: sum_w( A_w * sin(2π * f_w * pos + φ_w) )
        wave_phases = (
            2 * math.pi * (self.freqs.unsqueeze(0) + self.base_freqs.unsqueeze(0))
            * pos_norm + self.phases.unsqueeze(0)
        )  # [n_pos, n_waves]
        wave_values = self.amps.unsqueeze(0) * torch.sin(wave_phases)  # [n_pos, n_waves]

        # Project back to head_dim
        return self.decode_proj(wave_values)  # [n_pos, head_dim]


class WaveKVCache(nn.Module):
    """Wave-encoded KV cache with exact sliding window.

    Combines two storage mechanisms:
    1. Wave field: compressed representation of older tokens (O(n_waves))
    2. Sliding window: exact K,V for the most recent W tokens (O(W × dim))

    At attention time:
    - Recent tokens: exact K,V from the window (high quality)
    - Older tokens: reconstructed K,V from wave field (compressed)

    Args:
        n_layers: Number of transformer layers.
        n_heads: Number of attention heads.
        head_dim: Dimension per head.
        n_waves: Wave components per field.
        window_size: Exact sliding window size.
        max_seq_len: Maximum sequence length.
    """

    def __init__(
        self,
        n_layers: int,
        n_heads: int,
        head_dim: int,
        n_waves: int = 128,
        window_size: int = 64,
        max_seq_len: int = 8192,
    ):
        super().__init__()
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.n_waves = n_waves
        self.window_size = window_size
        self.max_seq_len = max_seq_len

        # Wave fields for K and V, per layer and head
        self.k_fields = nn.ModuleList([
            nn.ModuleList([
                WaveFieldKV(head_dim, n_waves, max_seq_len)
                for _ in range(n_heads)
            ])
            for _ in range(n_layers)
        ])
        self.v_fields = nn.ModuleList([
            nn.ModuleList([
                WaveFieldKV(head_dim, n_waves, max_seq_len)
                for _ in range(n_heads)
            ])
            for _ in range(n_layers)
        ])

        # Sliding window buffers (exact recent tokens)
        self.register_buffer("window_k", torch.zeros(
            n_layers, n_heads, window_size, head_dim))
        self.register_buffer("window_v", torch.zeros(
            n_layers, n_heads, window_size, head_dim))
        self.register_buffer("window_positions", torch.zeros(
            window_size, dtype=torch.long))

        self.current_pos = 0
        self.window_fill = 0

    def update(
        self,
        layer_idx: int,
        k: torch.Tensor,
        v: torch.Tensor,
        positions: torch.Tensor,
    ):
        """Add new K,V entries to the cache.

        Args:
            layer_idx: Which transformer layer.
            k: Key tensor [n_heads, seq_len, head_dim].
            v: Value tensor [n_heads, seq_len, head_dim].
            positions: Absolute positions [seq_len].
        """
        seq_len = k.shape[1]

        for h in range(self.n_heads):
            # Update wave fields with all new tokens
            self.k_fields[layer_idx][h].update_batch(k[h], positions)
            self.v_fields[layer_idx][h].update_batch(v[h], positions)

        # Update sliding window (circular buffer)
        for i in range(seq_len):
            slot = (self.current_pos + i) % self.window_size
            self.window_k[layer_idx, :, slot, :] = k[:, i, :]
            self.window_v[layer_idx, :, slot, :] = v[:, i, :]
            self.window_positions[slot] = positions[i]

        self.current_pos += seq_len
        self.window_fill = min(self.window_fill + seq_len, self.window_size)

    def reconstruct(
        self,
        layer_idx: int,
        query_positions: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Reconstruct full K,V for attention computation.

        Returns:
        - Recent tokens: exact values from sliding window
        - Older tokens: wave-field reconstructed values

        Args:
            layer_idx: Which transformer layer.
            query_positions: Positions to reconstruct for.
                If None, reconstructs all cached positions.

        Returns:
            (K, V) tensors [n_heads, total_positions, head_dim].
        """
        device = self.window_k.device

        # Sliding window positions and values
        if self.window_fill > 0:
            n_window = self.window_fill
            window_k = self.window_k[layer_idx, :, :n_window, :]  # [heads, window, dim]
            window_v = self.window_v[layer_idx, :, :n_window, :]
            window_pos = self.window_positions[:n_window]
        else:
            return (
                torch.zeros(self.n_heads, 0, self.head_dim, device=device),
                torch.zeros(self.n_heads, 0, self.head_dim, device=device),
            )

        # If total cached ≤ window size, just return the window (exact)
        if self.current_pos <= self.window_size:
            return window_k, window_v

        # Reconstruct older positions from wave fields
        n_old = self.current_pos - self.window_size
        old_positions = torch.arange(0, n_old, device=device)

        old_k_list = []
        old_v_list = []
        for h in range(self.n_heads):
            old_k_list.append(self.k_fields[layer_idx][h].reconstruct(old_positions))
            old_v_list.append(self.v_fields[layer_idx][h].reconstruct(old_positions))

        old_k = torch.stack(old_k_list, dim=0)  # [heads, n_old, dim]
        old_v = torch.stack(old_v_list, dim=0)

        # Concatenate: old (wave-reconstructed) + recent (exact window)
        full_k = torch.cat([old_k, window_k], dim=1)
        full_v = torch.cat([old_v, window_v], dim=1)

        return full_k, full_v

    def reset(self):
        """Clear all state."""
        self.current_pos = 0
        self.window_fill = 0
        self.window_k.zero_()
        self.window_v.zero_()
        self.window_positions.zero_()
        for layer_fields in self.k_fields:
            for field in layer_fields:
                field.reset()
        for layer_fields in self.v_fields:
            for field in layer_fields:
                field.reset()

    @property
    def memory_bytes(self) -> int:
        """Total memory used by the cache (wave params + window)."""
        wave_bytes = (
            self.n_layers * self.n_heads * self.n_waves * 3 * 2  # K+V fields, 3 params each
            * 4  # float32
        )
        window_bytes = (
            self.n_layers * self.n_heads * self.window_size * self.head_dim
            * 2  # K+V
            * 4  # float32
        )
        return wave_bytes + window_bytes

    @property
    def equivalent_standard_bytes(self) -> int:
        """Memory that a standard KV cache would use for the same seq length."""
        return (
            self.n_layers * self.n_heads * self.current_pos * self.head_dim
            * 2  # K+V
            * 4  # float32
        )
