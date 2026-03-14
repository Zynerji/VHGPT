"""Fused wave health metrics kernel."""

import torch
import triton
import triton.language as tl


@triton.jit
def _wave_health_kernel(
    FREQS,
    AMPS,
    PHASES,
    OUT,  # [5]: freq_mean, freq_std, amp_mean, amp_cv, phase_std
    N,
    BLOCK_SIZE: tl.constexpr,
):
    """Compute wave health metrics in a single fused kernel."""
    # Pass 1: compute means
    freq_sum = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    amp_sum = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    phase_sum = tl.zeros([BLOCK_SIZE], dtype=tl.float32)

    for off in range(0, N, BLOCK_SIZE):
        cols = off + tl.arange(0, BLOCK_SIZE)
        mask = cols < N
        f = tl.load(FREQS + cols, mask=mask, other=0.0).to(tl.float32)
        a = tl.load(AMPS + cols, mask=mask, other=0.0).to(tl.float32)
        p = tl.load(PHASES + cols, mask=mask, other=0.0).to(tl.float32)
        freq_sum += f
        amp_sum += a
        phase_sum += p

    freq_mean = tl.sum(freq_sum, axis=0) / N
    amp_mean = tl.sum(amp_sum, axis=0) / N
    phase_mean = tl.sum(phase_sum, axis=0) / N

    # Pass 2: compute variances
    freq_var = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    amp_var = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    phase_var = tl.zeros([BLOCK_SIZE], dtype=tl.float32)

    for off in range(0, N, BLOCK_SIZE):
        cols = off + tl.arange(0, BLOCK_SIZE)
        mask = cols < N
        f = tl.load(FREQS + cols, mask=mask, other=0.0).to(tl.float32)
        a = tl.load(AMPS + cols, mask=mask, other=0.0).to(tl.float32)
        p = tl.load(PHASES + cols, mask=mask, other=0.0).to(tl.float32)
        freq_var += (f - freq_mean) * (f - freq_mean)
        amp_var += (a - amp_mean) * (a - amp_mean)
        phase_var += (p - phase_mean) * (p - phase_mean)

    freq_std = tl.sqrt(tl.sum(freq_var, axis=0) / N)
    amp_std = tl.sqrt(tl.sum(amp_var, axis=0) / N)
    phase_std = tl.sqrt(tl.sum(phase_var, axis=0) / N)
    amp_cv = amp_std / (amp_mean + 1e-6)

    # Store results
    tl.store(OUT + 0, freq_mean)
    tl.store(OUT + 1, freq_std)
    tl.store(OUT + 2, amp_mean)
    tl.store(OUT + 3, amp_cv)
    tl.store(OUT + 4, phase_std)


def fused_wave_health(
    frequencies: torch.Tensor,
    amplitudes: torch.Tensor,
    phases: torch.Tensor,
) -> dict[str, float]:
    """Compute wave health metrics using fused Triton kernel.

    Args:
        frequencies: Wave frequencies [n_waves].
        amplitudes: Wave amplitudes [n_waves].
        phases: Wave phases [n_waves].

    Returns:
        Dictionary with health metrics.
    """
    N = frequencies.shape[0]
    out = torch.zeros(5, device=frequencies.device, dtype=torch.float32)

    BLOCK_SIZE = triton.next_power_of_2(N)
    BLOCK_SIZE = min(BLOCK_SIZE, 8192)

    _wave_health_kernel[(1,)](
        frequencies, amplitudes, phases, out,
        N,
        BLOCK_SIZE=BLOCK_SIZE,
    )

    return {
        "freq_mean": out[0].item(),
        "freq_std": out[1].item(),
        "amp_mean": out[2].item(),
        "amp_cv": out[3].item(),
        "phase_std": out[4].item(),
    }
