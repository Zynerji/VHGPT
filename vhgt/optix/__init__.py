"""VHGT OptiX 9.0 RT Core Extension.

Native OptiX acceleration for wave field sampling, replacing NVIDIA Warp.
Provides hardware-accelerated DMM, OMM, SER, and fused RT-linear projection.

Build: cd vhgt/optix && bash install.sh
"""

try:
    from vhgt.optix import vhgt_optix_ext
    OPTIX_AVAILABLE = True
except ImportError:
    OPTIX_AVAILABLE = False


def __getattr__(name):
    if name == "OptiXRTCoreEngine":
        from vhgt.optix.engine import OptiXRTCoreEngine
        return OptiXRTCoreEngine
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["OptiXRTCoreEngine", "OPTIX_AVAILABLE"]
