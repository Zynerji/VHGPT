"""Wave parameter quantization for extreme compression."""

from vhgt.quantize.fp8 import quantize_wave_params, dequantize_wave_params, QuantizedWaveParams

__all__ = ["quantize_wave_params", "dequantize_wave_params", "QuantizedWaveParams"]
