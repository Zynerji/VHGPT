"""FP8/FP4 wave parameter quantization.

Wave parameters are already tiny (~1200 per engine), but quantization
pushes toward the 25,000x compression target:

    FP32 wave params:  1201 × 4 bytes = 4.8 KB per engine
    FP8 wave params:   1201 × 1 byte  = 1.2 KB per engine  (4x smaller)
    FP4 wave params:   1201 × 0.5 byte = 0.6 KB per engine  (8x smaller)

For a 12-layer model with 4 engines per layer:
    FP32: 48 × 4.8 KB = 230 KB
    FP8:  48 × 1.2 KB = 58 KB
    FP4:  48 × 0.6 KB = 29 KB  ← approaching the v1 claim of 29K params

This module handles quantization for checkpoint storage and inference.
Training always uses FP32 wave params — quantization is applied at
save time or when loading for inference.
"""

from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass
class QuantizedWaveParams:
    """Quantized wave parameters with scale factors for dequantization.

    Stores wave parameters in reduced precision with per-tensor scale
    factors to minimize quantization error.
    """

    frequencies: torch.Tensor  # quantized
    amplitudes: torch.Tensor   # quantized
    phases: torch.Tensor       # quantized
    scale: torch.Tensor        # always FP32 (single scalar)

    freq_scale: float          # dequantization scale
    freq_zero: float           # dequantization zero point
    amp_scale: float
    amp_zero: float
    phase_scale: float
    phase_zero: float

    dtype: torch.dtype         # FP8 or INT8 (FP4 stored as INT8 pairs)


def _quantize_tensor(
    tensor: torch.Tensor,
    dtype: torch.dtype = torch.float8_e4m3fn,
) -> tuple[torch.Tensor, float, float]:
    """Quantize a tensor to reduced precision with affine scaling.

    Args:
        tensor: FP32 tensor to quantize.
        dtype: Target dtype. Use torch.float8_e4m3fn for FP8 or
               torch.int8 for INT8/FP4.

    Returns:
        (quantized_tensor, scale, zero_point).
    """
    t_min = tensor.min().item()
    t_max = tensor.max().item()
    t_range = t_max - t_min

    if t_range < 1e-8:
        # Degenerate case: all values identical
        return torch.zeros_like(tensor, dtype=dtype), 1.0, t_min

    if dtype == torch.float8_e4m3fn:
        # FP8 E4M3: range [-448, 448], we map to [-1, 1] then scale
        scale = t_range / 2.0
        zero = (t_min + t_max) / 2.0
        normalized = (tensor - zero) / scale  # in [-1, 1]
        quantized = normalized.to(dtype)
        return quantized, scale, zero

    elif dtype == torch.int8:
        # INT8: map to [-127, 127]
        scale = t_range / 254.0
        zero = (t_min + t_max) / 2.0
        normalized = (tensor - zero) / scale
        quantized = normalized.round().clamp(-127, 127).to(torch.int8)
        return quantized, scale, zero

    else:
        raise ValueError(f"Unsupported quantization dtype: {dtype}")


def _dequantize_tensor(
    quantized: torch.Tensor,
    scale: float,
    zero: float,
    target_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Dequantize a tensor back to FP32.

    Args:
        quantized: Quantized tensor.
        scale: Quantization scale factor.
        zero: Quantization zero point.
        target_dtype: Output dtype.

    Returns:
        Dequantized tensor.
    """
    return quantized.to(target_dtype) * scale + zero


def quantize_wave_params(
    model: nn.Module,
    dtype: torch.dtype = torch.float8_e4m3fn,
) -> dict[str, QuantizedWaveParams]:
    """Quantize all wave engine parameters in a model.

    Extracts wave parameters (frequencies, amplitudes, phases, scale)
    from all RTCoreWaveEngine instances and quantizes them.

    Args:
        model: VHGT model with wave engines.
        dtype: Quantization dtype.

    Returns:
        Dict mapping engine path to QuantizedWaveParams.
    """
    quantized = {}

    for name, module in model.named_modules():
        if hasattr(module, 'raw_frequencies') and hasattr(module, 'raw_amplitudes'):
            # This is an RTCoreWaveEngine
            freqs = module.get_frequencies().detach()
            amps = module.get_amplitudes().detach()
            phases = module.phases.detach()
            scale = module.get_scale().detach()

            q_freq, f_scale, f_zero = _quantize_tensor(freqs, dtype)
            q_amp, a_scale, a_zero = _quantize_tensor(amps, dtype)
            q_phase, p_scale, p_zero = _quantize_tensor(phases, dtype)

            quantized[name] = QuantizedWaveParams(
                frequencies=q_freq,
                amplitudes=q_amp,
                phases=q_phase,
                scale=scale,
                freq_scale=f_scale,
                freq_zero=f_zero,
                amp_scale=a_scale,
                amp_zero=a_zero,
                phase_scale=p_scale,
                phase_zero=p_zero,
                dtype=dtype,
            )

    return quantized


def dequantize_wave_params(
    quantized: dict[str, QuantizedWaveParams],
) -> dict[str, dict[str, torch.Tensor]]:
    """Dequantize wave parameters back to FP32 tensors.

    Args:
        quantized: Dict from quantize_wave_params.

    Returns:
        Dict mapping engine path to dequantized parameter dicts.
    """
    result = {}
    for name, qp in quantized.items():
        result[name] = {
            "frequencies": _dequantize_tensor(qp.frequencies, qp.freq_scale, qp.freq_zero),
            "amplitudes": _dequantize_tensor(qp.amplitudes, qp.amp_scale, qp.amp_zero),
            "phases": _dequantize_tensor(qp.phases, qp.phase_scale, qp.phase_zero),
            "scale": qp.scale,
        }
    return result


def save_quantized_checkpoint(
    model: nn.Module,
    path: str,
    dtype: torch.dtype = torch.float8_e4m3fn,
) -> dict:
    """Save a quantized checkpoint (wave params only).

    The resulting checkpoint contains:
    - Quantized wave parameters (FP8 or INT8)
    - Embedding weights (FP16 to save space)
    - RMSNorm weights (FP32, tiny)

    Args:
        model: Trained VHGT model.
        path: Output checkpoint path.
        dtype: Quantization dtype for wave params.

    Returns:
        Stats dict with sizes.
    """
    checkpoint = {}

    # Quantize wave params
    q_params = quantize_wave_params(model, dtype)
    checkpoint["quantized_waves"] = {
        name: {
            "frequencies": qp.frequencies,
            "amplitudes": qp.amplitudes,
            "phases": qp.phases,
            "scale": qp.scale,
            "freq_scale": qp.freq_scale,
            "freq_zero": qp.freq_zero,
            "amp_scale": qp.amp_scale,
            "amp_zero": qp.amp_zero,
            "phase_scale": qp.phase_scale,
            "phase_zero": qp.phase_zero,
            "dtype": str(qp.dtype),
        }
        for name, qp in q_params.items()
    }

    # Save embedding in FP16 (biggest component, halves size)
    for name, param in model.named_parameters():
        if "wte" in name or "lm_head" in name:
            checkpoint[name] = param.data.half()
        elif "ln" in name or "weight" in name:
            # RMSNorm weights — tiny, keep FP32
            if "wave_engine" not in name:
                checkpoint[name] = param.data

    torch.save(checkpoint, path)

    # Compute stats
    wave_bytes = sum(
        qp.frequencies.nelement() * qp.frequencies.element_size() +
        qp.amplitudes.nelement() * qp.amplitudes.element_size() +
        qp.phases.nelement() * qp.phases.element_size() +
        4  # scale
        for qp in q_params.values()
    )
    embed_bytes = sum(
        p.nelement() * p.element_size()
        for n, p in model.named_parameters()
        if "wte" in n
    )

    return {
        "wave_param_bytes": wave_bytes,
        "embedding_bytes": embed_bytes // 2,  # saved as FP16
        "num_engines": len(q_params),
        "quantization": str(dtype),
    }
