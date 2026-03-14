"""Geometric phase encoding with learnable harmonics."""

import math

import torch
import torch.nn as nn


class PhaseEncoding(nn.Module):
    """Geometric phase encoding using sinusoidal basis functions.

    Encodes scalar or low-dimensional inputs into a rich conditioning
    space using learnable harmonics at multiple frequencies.

    Args:
        input_dim: Dimension of input to encode.
        output_dim: Desired conditioning dimension.
        num_phases: Number of geometric phase channels.
        num_harmonics: Number of harmonics per phase channel.
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        num_phases: int = 5,
        num_harmonics: int = 4,
    ):
        super().__init__()
        self.num_phases = num_phases
        self.num_harmonics = num_harmonics

        # Total encoding dimension before projection
        encoding_dim = input_dim * num_phases * num_harmonics * 2  # sin + cos

        # Learnable frequency scales per phase
        self.log_freqs = nn.Parameter(
            torch.linspace(math.log(1.0), math.log(100.0), num_phases * num_harmonics)
        )

        # Projection to output dimension
        self.proj = nn.Linear(encoding_dim, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode input into phase-based conditioning.

        Args:
            x: Input tensor [..., input_dim].

        Returns:
            Phase encoding [..., output_dim].
        """
        freqs = self.log_freqs.exp()  # [num_phases * num_harmonics]

        # x: [..., input_dim] -> [..., input_dim, 1] * [1, num_freqs]
        # = [..., input_dim, num_freqs]
        angles = x.unsqueeze(-1) * freqs.unsqueeze(0)

        # Sinusoidal encoding: [..., input_dim, num_freqs, 2]
        encoding = torch.stack([angles.sin(), angles.cos()], dim=-1)

        # Flatten: [..., input_dim * num_freqs * 2]
        encoding = encoding.flatten(-3)

        return self.proj(encoding)
