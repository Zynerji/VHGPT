"""Cross-wave attention for frequency band interactions.

Allows wave engines across different layers and projection types
to share information about their wave field states. This enables
the model to discover and exploit correlations between wave fields —
for example, learning that certain frequency patterns in the attention
projection should be mirrored in the MLP projection.

Architecture:
- Input: wave parameters from all engines in the model
- Each engine's (freq, amp, phase) is projected to a token embedding
- Non-causal bidirectional self-attention discovers inter-wave correlations
- Output modulates wave amplitudes via multiplicative gating

This is analogous to cross-symbol attention in financial models,
where different securities attend to each other's features.
Here, different wave engines attend to each other's frequency spectra.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class CrossWaveBlock(nn.Module):
    """Single cross-wave attention block.

    Pre-norm transformer block with non-causal bidirectional attention.

    Args:
        dim: Embedding dimension for wave tokens.
        n_heads: Number of attention heads.
    """

    def __init__(self, dim: int, n_heads: int):
        super().__init__()
        assert dim % n_heads == 0

        self.n_heads = n_heads
        self.head_dim = dim // n_heads

        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)

        self.norm2 = nn.LayerNorm(dim)
        # SwiGLU FFN
        hidden = int(dim * 8 / 3)
        self.w_gate = nn.Linear(dim, hidden, bias=False)
        self.w_up = nn.Linear(dim, hidden, bias=False)
        self.w_down = nn.Linear(hidden, dim, bias=False)

        # Scale init for residual stability
        nn.init.normal_(self.proj.weight, std=0.02)
        nn.init.normal_(self.w_down.weight, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass with bidirectional attention.

        Args:
            x: Wave token embeddings [batch, n_engines, dim].

        Returns:
            Updated embeddings [batch, n_engines, dim].
        """
        B, N, C = x.shape

        # Self-attention (non-causal — every engine sees every other)
        h = self.norm1(x)
        qkv = self.qkv(h).reshape(B, N, 3, self.n_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # [3, B, heads, N, head_dim]
        q, k, v = qkv.unbind(0)

        attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        attn_out = attn_out.transpose(1, 2).reshape(B, N, C)
        x = x + self.proj(attn_out)

        # SwiGLU FFN
        h = self.norm2(x)
        x = x + self.w_down(F.silu(self.w_gate(h)) * self.w_up(h))

        return x


class CrossWaveAttention(nn.Module):
    """Cross-wave attention module for inter-engine frequency band interaction.

    Placed after all transformer blocks, before the final norm + LM head.
    Collects wave parameters from all engines in the model, processes them
    through bidirectional attention blocks, and modulates wave amplitudes.

    The module is lightweight (typically 2 layers, 4 heads) and adds
    minimal compute overhead.

    Args:
        n_engines: Number of wave engines in the model (4 per layer × n_layers).
        wave_param_dim: Dimension of wave parameters per engine (actual_waves × 3).
        embed_dim: Internal embedding dimension for cross-wave tokens.
        n_heads: Number of attention heads.
        n_layers: Number of cross-wave attention blocks.
    """

    def __init__(
        self,
        n_engines: int,
        wave_param_dim: int,
        embed_dim: int = 256,
        n_heads: int = 4,
        n_layers: int = 2,
    ):
        super().__init__()
        self.n_engines = n_engines
        self.wave_param_dim = wave_param_dim
        self.embed_dim = embed_dim

        # Project wave params to embedding space
        self.input_proj = nn.Linear(wave_param_dim, embed_dim, bias=False)

        # Cross-wave attention blocks
        self.blocks = nn.ModuleList([
            CrossWaveBlock(embed_dim, n_heads)
            for _ in range(n_layers)
        ])

        # Output: amplitude modulation gates (multiplicative, zero-init)
        self.output_proj = nn.Linear(embed_dim, wave_param_dim // 3, bias=False)
        nn.init.zeros_(self.output_proj.weight)  # Start as identity (no modulation)

    def forward(
        self,
        wave_params: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    ) -> list[torch.Tensor]:
        """Process wave parameters through cross-wave attention.

        Args:
            wave_params: List of (freqs, amps, phases) tuples, one per engine.
                Each tensor has shape [actual_waves].

        Returns:
            List of amplitude modulation factors, one per engine.
            Each tensor has shape [actual_waves], to be multiplied with amplitudes.
        """
        # Stack wave params into tokens: [1, n_engines, wave_param_dim]
        tokens = []
        for freqs, amps, phases in wave_params:
            token = torch.cat([freqs, amps, phases], dim=-1)  # [wave_param_dim]
            tokens.append(token)

        x = torch.stack(tokens, dim=0).unsqueeze(0)  # [1, n_engines, wave_param_dim]

        # Project to embedding space
        x = self.input_proj(x)  # [1, n_engines, embed_dim]

        # Cross-wave attention blocks
        for block in self.blocks:
            x = block(x)

        # Output amplitude modulation gates
        gates = self.output_proj(x)  # [1, n_engines, actual_waves]
        gates = 1.0 + torch.tanh(gates)  # Multiplicative gate in [0, 2]

        return [gates[0, i] for i in range(self.n_engines)]

    def collect_wave_params(self, model: nn.Module) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Collect wave parameters from all RTCoreWaveEngine instances in a model.

        Args:
            model: VHGT model containing wave engines.

        Returns:
            List of (freqs, amps, phases) tuples.
        """
        params = []
        for module in model.modules():
            if hasattr(module, "get_frequencies") and hasattr(module, "get_amplitudes"):
                freqs = module.get_frequencies()
                amps = module.get_amplitudes()
                phases = module.phases
                params.append((freqs, amps, phases))
        return params

    def apply_modulation(
        self,
        model: nn.Module,
        modulation_factors: list[torch.Tensor],
    ):
        """Apply amplitude modulation factors to wave engines.

        Args:
            model: VHGT model containing wave engines.
            modulation_factors: List of amplitude scales from forward().
        """
        idx = 0
        for module in model.modules():
            if hasattr(module, "raw_amplitudes") and hasattr(module, "get_frequencies"):
                if idx < len(modulation_factors):
                    # Modulate amplitudes (in raw parameter space)
                    with torch.no_grad():
                        module.raw_amplitudes.mul_(modulation_factors[idx])
                idx += 1
