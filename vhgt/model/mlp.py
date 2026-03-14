"""SwiGLU MLP with RT core weights."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from vhgt.rtcore.layers import RTCoreLinear


class RTCoreSwiGLU(nn.Module):
    """SwiGLU MLP block using RT core wave layers.

    Implements: silu(gate) * up -> down
    Gate and up projections are fused into a single RTCoreLinear.

    Args:
        n_embd: Embedding dimension.
        num_waves: Number of wave components per projection.
        mesh_resolution: RT mesh grid resolution.
        mlp_ratio: Intermediate dimension ratio (default 8/3 for SwiGLU).
    """

    def __init__(
        self,
        n_embd: int,
        num_waves: int = 400,
        mesh_resolution: int = 128,
        mlp_ratio: float = 8 / 3,
    ):
        super().__init__()
        hidden_dim = int(n_embd * mlp_ratio)
        # Fused gate + up projection
        self.gate_up = RTCoreLinear(n_embd, 2 * hidden_dim, num_waves, mesh_resolution)
        # Down projection
        self.down = RTCoreLinear(hidden_dim, n_embd, num_waves, mesh_resolution)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate_up = self.gate_up(x)
        gate, up = gate_up.chunk(2, dim=-1)
        x = F.silu(gate) * up
        return self.down(x)

    def wave_health_loss(self, target_cv: float = 0.15) -> torch.Tensor:
        return (
            self.gate_up.wave_health_loss(target_cv)
            + self.down.wave_health_loss(target_cv)
        )
