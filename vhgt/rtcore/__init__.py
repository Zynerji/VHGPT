"""RT Core wave engine for procedural weight generation."""


def __getattr__(name):
    if name == "RTCoreWaveEngine":
        from vhgt.rtcore.engine import RTCoreWaveEngine
        return RTCoreWaveEngine
    if name == "RTCoreLinear":
        from vhgt.rtcore.layers import RTCoreLinear
        return RTCoreLinear
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["RTCoreWaveEngine", "RTCoreLinear"]
