"""Multiplicative gated conditioning with zero-init."""

import torch
import torch.nn as nn


class GatedConditioning(nn.Module):
    """Multiplicative gated conditioning layer.

    Applies conditioning via: output = x * (1 + gate * condition)

    Zero-init ensures the model starts as identity and gradually learns
    to incorporate conditioning signals.

    Args:
        dim: Feature dimension.
        cond_dim: Conditioning dimension (defaults to dim).
        zero_init: Initialize gate to zero for identity start.
    """

    def __init__(self, dim: int, cond_dim: int | None = None, zero_init: bool = True):
        super().__init__()
        cond_dim = cond_dim or dim
        self.proj = nn.Linear(cond_dim, dim, bias=False)
        self.gate = nn.Parameter(torch.zeros(dim) if zero_init else torch.ones(dim))

    def forward(self, x: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        """Apply gated conditioning.

        Args:
            x: Input tensor [..., dim].
            condition: Conditioning tensor [..., cond_dim].

        Returns:
            Conditioned output [..., dim].
        """
        cond = self.proj(condition)
        return x * (1.0 + self.gate * cond)
