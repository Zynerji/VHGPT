"""Fused Triton kernels for VHGT."""


def __getattr__(name):
    if name == "fused_rmsnorm":
        from vhgt.kernels.normalization import fused_rmsnorm
        return fused_rmsnorm
    if name == "fused_wave_health":
        from vhgt.kernels.wave_health import fused_wave_health
        return fused_wave_health
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["fused_rmsnorm", "fused_wave_health"]
