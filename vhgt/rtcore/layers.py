"""RTCoreLinear — drop-in nn.Linear replacement using RT core weight generation."""

import torch
import torch.nn as nn

# ---------------------------------------------------------------------------
# Backend auto-detection: prefer OptiX, fall back to Warp.
# ---------------------------------------------------------------------------
_RTCORE_BACKEND = None  # will be set on first RTCoreLinear instantiation
_RTCoreEngine = None

try:
    from vhgt.optix.engine import OptiXRTCoreEngine as _OptiXEngine
    _optix_available = True
except Exception:
    _optix_available = False

from .engine import RTCoreWaveEngine as _WarpEngine


def _select_backend():
    """Choose the best available RT core backend (called once)."""
    global _RTCORE_BACKEND, _RTCoreEngine
    if _RTCORE_BACKEND is not None:
        return

    if _optix_available:
        try:
            # OptiX init requires an active CUDA context.
            # Force one via torch if needed.
            import torch
            if torch.cuda.is_available():
                _ = torch.zeros(1, device="cuda")
            _RTCoreEngine = _OptiXEngine
            _RTCORE_BACKEND = "optix"
            print("[RTCoreLinear] Using OptiX RT core backend")
            return
        except Exception as e:
            print(f"[RTCoreLinear] OptiX init failed ({e}), falling back to Warp")

    _RTCoreEngine = _WarpEngine
    _RTCORE_BACKEND = "warp"
    print("[RTCoreLinear] Using Warp RT core backend")


class RTCoreLinear(nn.Module):
    """Linear layer using RT core wave engine.

    Drop-in replacement for nn.Linear where weights are generated
    procedurally via RT core ray-mesh intersection instead of
    being stored in memory.

    Automatically selects the best available backend:
      1. OptiX  (vhgt.optix.engine.OptiXRTCoreEngine)
      2. Warp   (vhgt.rtcore.engine.RTCoreWaveEngine)

    Args:
        in_features: Input dimension.
        out_features: Output dimension.
        num_waves: Number of wave components.
        mesh_resolution: RT mesh grid resolution.
        geometry: Platonic solid for wave coefficients.
        bilinear: Use bilinear sampling.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        num_waves: int = 400,
        mesh_resolution: int = 128,
        geometry: str = "dodecahedron",
        bilinear: bool = True,
    ):
        super().__init__()
        _select_backend()
        # Common kwargs accepted by both OptiX and Warp backends
        kwargs = dict(
            in_features=in_features,
            out_features=out_features,
            num_waves=num_waves,
            mesh_resolution=mesh_resolution,
            geometry=geometry,
        )
        # bilinear is Warp-only; OptiX always uses single-ray (RT core hardware)
        if _RTCORE_BACKEND == "warp":
            kwargs["bilinear"] = bilinear
        self.wave_engine = _RTCoreEngine(**kwargs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.wave_engine(x)

    def wave_health_loss(self, target_cv: float = 0.15) -> torch.Tensor:
        return self.wave_engine.wave_health_loss(target_cv)

    def wave_health_metrics(self) -> dict:
        return self.wave_engine.wave_health_metrics()
