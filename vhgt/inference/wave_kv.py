"""Drop-in wave-encoded KV cache for any transformer.

Replaces O(layers x seq x heads x dim) KV cache memory with
O(layers x heads x n_waves) wave fields plus a small exact sliding
window for recent tokens.

Memory comparison (48-layer, 25-head, 1024-token context, bf16):
  Standard: 314 MB
  Wave:     24 MB  (13x compression)

Works with any transformer that uses (k, v) tuple KV caching.
The wave cache produces identical (k, v) tuples — the attention
layer never knows the difference.

Usage with VHGPT:
    engine = VHGTInferenceEngine.from_checkpoint(
        "model.pt", kv_mode="wave"
    )

Standalone usage with any GPT:
    from vhgt.inference.wave_kv import WaveKVManager

    manager = WaveKVManager(
        n_layers=32, n_heads=32, head_dim=128,
        n_waves=128, window_size=64,
    )

    # In your generate loop, for each layer:
    kv_cache = manager.get_kv(layer_idx)      # (k, v) or None
    output, new_kv = block(x, kv_cache=kv_cache, ...)
    manager.absorb(layer_idx, new_kv, n_new=T)

    # After all layers processed for this step:
    manager.step()

    # Check compression stats:
    print(manager.stats())
"""

import torch
import torch.nn as nn

from vhgt.model.wave_kv_cache import WaveKVCache


class WaveKVManager:
    """Manages wave-encoded KV cache across all transformer layers.

    Sits between the generate loop and per-layer attention.
    Produces standard (k, v) tuples that attention expects,
    but compresses history via wave interference fields.

    Compatible with any transformer using this KV cache pattern:
        cached_k, cached_v = kv_cache
        k = torch.cat([cached_k, k], dim=2)

    Args:
        n_layers: Number of transformer layers.
        n_heads: Number of attention heads.
        head_dim: Dimension per attention head.
        n_waves: Wave components per field (more = better quality, more memory).
        window_size: Exact sliding window for recent tokens.
        max_seq_len: Maximum expected sequence length.
        device: Device for cache tensors.
    """

    def __init__(
        self,
        n_layers: int,
        n_heads: int,
        head_dim: int,
        n_waves: int = 128,
        window_size: int = 64,
        max_seq_len: int = 8192,
        device: torch.device = torch.device("cuda"),
    ):
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.device = device

        self.cache = WaveKVCache(
            n_layers=n_layers,
            n_heads=n_heads,
            head_dim=head_dim,
            n_waves=n_waves,
            window_size=window_size,
            max_seq_len=max_seq_len,
        ).to(device)

        self._total_pos = 0
        self._step_tokens = 0

    def get_kv(
        self, layer_idx: int
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Get cached (k, v) for a layer's attention computation.

        Returns the same format as standard KV caches:
        (k, v) each shaped [batch=1, n_heads, cached_seq, head_dim].

        Returns None if no tokens have been cached yet.
        """
        if self._total_pos == 0:
            return None

        # Reconstruct from wave fields + sliding window
        k, v = self.cache.reconstruct(layer_idx)
        # k, v are [n_heads, total_pos, head_dim]
        # Add batch dim to match standard cache format
        return k.unsqueeze(0), v.unsqueeze(0)

    def absorb(
        self,
        layer_idx: int,
        new_kv: tuple[torch.Tensor, torch.Tensor],
        n_new: int,
    ):
        """Store new K, V from attention output into wave cache.

        The attention layer returns (full_k, full_v) which is
        [cached + new] concatenated. We extract just the new
        tokens and feed them to the wave fields.

        Args:
            layer_idx: Which transformer layer.
            new_kv: (k, v) from attention, each [B, heads, full_seq, dim].
            n_new: Number of NEW tokens in this step (to slice from end).
        """
        full_k, full_v = new_kv
        # Extract only the new tokens (last n_new positions)
        k_new = full_k[0, :, -n_new:, :]  # [heads, n_new, dim]
        v_new = full_v[0, :, -n_new:, :]

        positions = torch.arange(
            self._total_pos,
            self._total_pos + n_new,
            device=self.device,
        )

        self.cache.update(layer_idx, k_new, v_new, positions)
        self._step_tokens = n_new

    def step(self):
        """Advance position counter. Call after all layers processed."""
        self._total_pos += self._step_tokens
        self._step_tokens = 0

    def reset(self):
        """Clear all cached state."""
        self.cache.reset()
        self._total_pos = 0
        self._step_tokens = 0

    @property
    def seq_len(self) -> int:
        """Current number of cached positions."""
        return self._total_pos

    def stats(self) -> dict:
        """Memory usage statistics."""
        wave_mb = self.cache.memory_bytes / 1e6
        std_mb = self.cache.equivalent_standard_bytes / 1e6
        ratio = std_mb / wave_mb if wave_mb > 0 else 0
        return {
            "cached_tokens": self._total_pos,
            "wave_cache_mb": round(wave_mb, 2),
            "standard_cache_mb": round(std_mb, 2),
            "compression_ratio": round(ratio, 1),
        }

    @classmethod
    def for_model(
        cls,
        model: nn.Module,
        n_waves: int = 128,
        window_size: int = 64,
        max_seq_len: int = 8192,
    ) -> "WaveKVManager":
        """Auto-create a WaveKVManager from any transformer model.

        Inspects the model to determine n_layers, n_heads, head_dim.
        Works with VHGPT, GPT-2, LLaMA, Mistral, and most HuggingFace
        transformer architectures.

        Args:
            model: A transformer model.
            n_waves: Wave components (128 = good quality, 64 = max compression).
            window_size: Exact window for recent tokens.
            max_seq_len: Maximum sequence length.

        Returns:
            Configured WaveKVManager.
        """
        config = getattr(model, "config", None)

        # Try VHGPT config
        if config and hasattr(config, "n_layer"):
            n_layers = config.n_layer
            n_heads = config.n_head
            head_dim = config.n_embd // config.n_head
        # Try HuggingFace config
        elif config and hasattr(config, "num_hidden_layers"):
            n_layers = config.num_hidden_layers
            n_heads = getattr(config, "num_attention_heads", 32)
            hidden = getattr(config, "hidden_size", 4096)
            head_dim = hidden // n_heads
        # Try counting layers directly
        else:
            blocks = None
            for name in ["blocks", "layers", "h", "model.layers"]:
                blocks = getattr(model, name, None)
                if blocks is not None:
                    break
            if blocks is None:
                raise ValueError(
                    "Cannot auto-detect model architecture. "
                    "Pass n_layers, n_heads, head_dim explicitly."
                )
            n_layers = len(blocks)
            # Try to find head count from first attention layer
            first = blocks[0]
            attn = getattr(first, "attn", getattr(first, "self_attn", None))
            if attn and hasattr(attn, "n_head"):
                n_heads = attn.n_head
                head_dim = attn.head_dim
            elif attn and hasattr(attn, "num_heads"):
                n_heads = attn.num_heads
                head_dim = attn.head_dim
            else:
                raise ValueError(
                    "Cannot detect n_heads/head_dim. Pass explicitly."
                )

        device = next(model.parameters()).device

        return cls(
            n_layers=n_layers,
            n_heads=n_heads,
            head_dim=head_dim,
            n_waves=n_waves,
            window_size=window_size,
            max_seq_len=max_seq_len,
            device=device,
        )
