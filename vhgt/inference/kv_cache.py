"""Standard KV cache for efficient autoregressive inference."""

import torch


class KVCache:
    """Key-Value cache for transformer inference.

    Pre-allocates cache tensors and manages position tracking
    for efficient autoregressive generation.

    Args:
        n_layers: Number of transformer layers.
        max_seq_len: Maximum sequence length to cache.
        n_heads: Number of attention heads.
        head_dim: Dimension per attention head.
        device: Device to allocate cache on.
        dtype: Data type for cache tensors.
    """

    def __init__(
        self,
        n_layers: int,
        max_seq_len: int,
        n_heads: int,
        head_dim: int,
        device: torch.device = torch.device("cuda"),
        dtype: torch.dtype = torch.bfloat16,
    ):
        self.n_layers = n_layers
        self.max_seq_len = max_seq_len
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.current_pos = 0

        # Pre-allocate cache: [n_layers, 2, batch=1, n_heads, max_seq, head_dim]
        self.cache_k = torch.zeros(
            n_layers, 1, n_heads, max_seq_len, head_dim,
            device=device, dtype=dtype,
        )
        self.cache_v = torch.zeros(
            n_layers, 1, n_heads, max_seq_len, head_dim,
            device=device, dtype=dtype,
        )

    def update(
        self,
        layer_idx: int,
        k: torch.Tensor,
        v: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Update cache for a layer and return full cached K, V.

        Args:
            layer_idx: Which transformer layer.
            k: New key tensor [batch, n_heads, seq_len, head_dim].
            v: New value tensor [batch, n_heads, seq_len, head_dim].

        Returns:
            (cached_k, cached_v) up to current position.
        """
        seq_len = k.size(2)
        end_pos = self.current_pos + seq_len

        self.cache_k[layer_idx, :, :, self.current_pos:end_pos, :] = k
        self.cache_v[layer_idx, :, :, self.current_pos:end_pos, :] = v

        return (
            self.cache_k[layer_idx, :, :, :end_pos, :],
            self.cache_v[layer_idx, :, :, :end_pos, :],
        )

    def advance(self, n_tokens: int = 1):
        """Advance the position counter after processing tokens."""
        self.current_pos += n_tokens

    def reset(self):
        """Reset cache to empty state."""
        self.current_pos = 0
        self.cache_k.zero_()
        self.cache_v.zero_()

    @property
    def seq_len(self) -> int:
        """Current cached sequence length."""
        return self.current_pos
