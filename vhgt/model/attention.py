"""RT Core attention with RoPE and KV cache support."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from vhgt.rtcore.layers import RTCoreLinear
from vhgt.model.rope import apply_rotary_emb


class RTCoreAttention(nn.Module):
    """Multi-head attention using RT core wave layers.

    Features:
    - QKV projections via RTCoreLinear (procedural weights)
    - RoPE (Rotary Position Embeddings)
    - KV cache for efficient autoregressive inference
    - Flash Attention via F.scaled_dot_product_attention

    Args:
        n_embd: Embedding dimension.
        n_head: Number of attention heads.
        num_waves: Number of wave components per projection.
        mesh_resolution: RT mesh grid resolution.
        use_rope: Whether to apply rotary position embeddings.
    """

    def __init__(
        self,
        n_embd: int,
        n_head: int,
        num_waves: int = 400,
        mesh_resolution: int = 128,
        use_rope: bool = True,
    ):
        super().__init__()
        assert n_embd % n_head == 0

        self.n_head = n_head
        self.n_embd = n_embd
        self.head_dim = n_embd // n_head
        self.use_rope = use_rope

        # QKV projection using RT core wave layer
        self.c_attn = RTCoreLinear(n_embd, 3 * n_embd, num_waves, mesh_resolution)
        # Output projection
        self.c_proj = RTCoreLinear(n_embd, n_embd, num_waves, mesh_resolution)

    def forward(
        self,
        x: torch.Tensor,
        freqs_cis: torch.Tensor = None,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
        start_pos: int = 0,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        """Forward pass.

        Args:
            x: Input tensor [batch, seq, n_embd].
            freqs_cis: RoPE frequency tensor [seq, head_dim // 2].
            kv_cache: Optional (cached_k, cached_v) tensors.
            start_pos: Position offset for KV cache.

        Returns:
            (output, new_kv_cache) where new_kv_cache is (k, v) for caching.
        """
        B, T, C = x.size()

        # QKV projection
        qkv = self.c_attn(x)
        q, k, v = qkv.split(self.n_embd, dim=2)

        # Reshape for multi-head attention
        q = q.view(B, T, self.n_head, self.head_dim)
        k = k.view(B, T, self.n_head, self.head_dim)
        v = v.view(B, T, self.n_head, self.head_dim)

        # Apply RoPE
        if self.use_rope and freqs_cis is not None:
            q, k = apply_rotary_emb(q, k, freqs_cis)

        # Transpose to [B, n_head, T, head_dim]
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        # KV cache handling
        new_kv_cache = None
        if kv_cache is not None:
            cached_k, cached_v = kv_cache
            k = torch.cat([cached_k, k], dim=2)
            v = torch.cat([cached_v, v], dim=2)
            new_kv_cache = (k, v)
        elif start_pos == 0:
            new_kv_cache = (k, v)

        # Flash Attention via PyTorch 2.0+
        y = F.scaled_dot_product_attention(q, k, v, is_causal=(kv_cache is None))

        y = y.transpose(1, 2).contiguous().view(B, T, C)

        return self.c_proj(y), new_kv_cache

    def wave_health_loss(self, target_cv: float = 0.15) -> torch.Tensor:
        return (
            self.c_attn.wave_health_loss(target_cv)
            + self.c_proj.wave_health_loss(target_cv)
        )
