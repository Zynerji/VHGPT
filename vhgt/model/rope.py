"""Rotary Position Embeddings (RoPE)."""

import torch


def precompute_freqs_cis(dim: int, max_seq_len: int, theta: float = 10000.0) -> torch.Tensor:
    """Precompute the frequency tensor for RoPE.

    Args:
        dim: Head dimension (must be even).
        max_seq_len: Maximum sequence length to precompute.
        theta: Base frequency scaling factor.

    Returns:
        Complex frequency tensor of shape [max_seq_len, dim // 2].
    """
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2).float() / dim))
    t = torch.arange(max_seq_len, dtype=torch.float32)
    freqs = torch.outer(t, freqs)
    return torch.polar(torch.ones_like(freqs), freqs)  # complex64


def apply_rotary_emb(
    xq: torch.Tensor,
    xk: torch.Tensor,
    freqs_cis: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply rotary embeddings to query and key tensors.

    Args:
        xq: Query tensor [batch, seq, n_heads, head_dim].
        xk: Key tensor [batch, seq, n_kv_heads, head_dim].
        freqs_cis: Precomputed frequency tensor [seq, head_dim // 2].

    Returns:
        Rotated (query, key) tensors with same shapes as inputs.
    """
    # Reshape to complex pairs: [..., head_dim] -> [..., head_dim//2, 2] -> complex
    xq_c = torch.view_as_complex(xq.float().reshape(*xq.shape[:-1], -1, 2))
    xk_c = torch.view_as_complex(xk.float().reshape(*xk.shape[:-1], -1, 2))

    # Broadcast freqs_cis to match: [1, seq, 1, head_dim//2]
    freqs = freqs_cis.unsqueeze(0).unsqueeze(2)

    # Apply rotation via complex multiplication
    xq_out = torch.view_as_real(xq_c * freqs).flatten(-2)
    xk_out = torch.view_as_real(xk_c * freqs).flatten(-2)

    return xq_out.type_as(xq), xk_out.type_as(xk)
