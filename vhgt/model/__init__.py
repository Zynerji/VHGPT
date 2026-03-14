"""Transformer model with RT Core procedural weights."""


def __getattr__(name):
    if name in ("VHGT", "VHGTBlock", "RMSNorm"):
        from vhgt.model.transformer import VHGT, VHGTBlock, RMSNorm
        return {"VHGT": VHGT, "VHGTBlock": VHGTBlock, "RMSNorm": RMSNorm}[name]
    if name == "RTCoreAttention":
        from vhgt.model.attention import RTCoreAttention
        return RTCoreAttention
    if name == "RTCoreSwiGLU":
        from vhgt.model.mlp import RTCoreSwiGLU
        return RTCoreSwiGLU
    if name in ("RTCoreMoELayer", "ExpertRouter"):
        from vhgt.model.moe import RTCoreMoELayer, ExpertRouter
        return {"RTCoreMoELayer": RTCoreMoELayer, "ExpertRouter": ExpertRouter}[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "VHGT", "VHGTBlock", "RMSNorm", "RTCoreAttention", "RTCoreSwiGLU",
    "RTCoreMoELayer", "ExpertRouter",
]
