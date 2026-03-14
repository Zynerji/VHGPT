"""Fused RMSNorm Triton kernel."""

import torch
import triton
import triton.language as tl


@triton.jit
def _rmsnorm_fwd_kernel(
    X,
    W,
    Y,
    stride_x,
    N,
    eps,
    BLOCK_SIZE: tl.constexpr,
):
    """Fused RMSNorm forward kernel.

    Computes: y = x * rsqrt(mean(x^2) + eps) * w
    """
    row = tl.program_id(0)
    X += row * stride_x
    Y += row * stride_x

    # Compute mean(x^2)
    _var = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    for off in range(0, N, BLOCK_SIZE):
        cols = off + tl.arange(0, BLOCK_SIZE)
        mask = cols < N
        x = tl.load(X + cols, mask=mask, other=0.0).to(tl.float32)
        _var += x * x

    var = tl.sum(_var, axis=0) / N
    rstd = 1.0 / tl.sqrt(var + eps)

    # Normalize and scale
    for off in range(0, N, BLOCK_SIZE):
        cols = off + tl.arange(0, BLOCK_SIZE)
        mask = cols < N
        x = tl.load(X + cols, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(W + cols, mask=mask, other=0.0).to(tl.float32)
        y = x * rstd * w
        tl.store(Y + cols, y, mask=mask)


def fused_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Fused RMSNorm using Triton kernel.

    Args:
        x: Input tensor [..., dim].
        weight: Scale parameter [dim].
        eps: Numerical stability epsilon.

    Returns:
        Normalized tensor [..., dim].
    """
    orig_shape = x.shape
    x = x.view(-1, orig_shape[-1])
    N = x.shape[-1]

    y = torch.empty_like(x)

    BLOCK_SIZE = triton.next_power_of_2(N)
    BLOCK_SIZE = min(BLOCK_SIZE, 8192)

    num_rows = x.shape[0]
    _rmsnorm_fwd_kernel[(num_rows,)](
        x, weight, y,
        x.stride(0),
        N,
        eps,
        BLOCK_SIZE=BLOCK_SIZE,
    )

    return y.view(orig_shape)
