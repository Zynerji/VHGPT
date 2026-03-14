"""Multi-Level-of-Detail (LOD) wave engine.

VHGT's unique advantage for speculative decoding: the same wave parameters
can generate weights at different mesh resolutions. A low-resolution mesh
(32×32) produces approximate weights quickly, while a high-resolution mesh
(128×128) produces accurate weights.

This enables speculative decoding WITHOUT a separate draft model:
- Draft: 32×32 mesh → fast, approximate weights → generate N candidate tokens
- Verify: 128×128 mesh → accurate weights → verify candidates in one batch

The wave params are identical — only the sampling precision changes.
"""

import torch
import torch.nn as nn

from vhgt.rtcore.engine import RTCoreWaveEngine


class MultiLODEngine(nn.Module):
    """Wave engine with multiple levels of detail.

    Wraps a primary RTCoreWaveEngine and creates LOD variants that share
    the same wave parameters but use different mesh resolutions.

    The LOD engines share parameter tensors (zero additional storage) and
    only differ in mesh resolution → different tile buffer sizes.

    Args:
        in_features: Input dimension.
        out_features: Output dimension.
        num_waves: Number of wave components.
        resolutions: Dict of LOD name → mesh resolution.
            Default: {"draft": 32, "standard": 128}
        geometry: Platonic solid for wave coefficients.
        bilinear: Use bilinear sampling for standard LOD.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        num_waves: int = 400,
        resolutions: dict[str, int] | None = None,
        geometry: str = "dodecahedron",
        bilinear: bool = True,
    ):
        super().__init__()

        if resolutions is None:
            resolutions = {"draft": 32, "standard": 128}

        self.resolutions = resolutions
        self._active_lod = "standard"

        # Primary engine (highest resolution, owns the parameters)
        max_res_name = max(resolutions, key=resolutions.get)
        self.primary = RTCoreWaveEngine(
            in_features=in_features,
            out_features=out_features,
            num_waves=num_waves,
            mesh_resolution=resolutions[max_res_name],
            geometry=geometry,
            bilinear=bilinear,
        )

        # LOD engines share parameters but use different mesh resolutions.
        # We build them lazily on first use to avoid allocating meshes
        # that might not be needed.
        self._lod_engines: dict[str, RTCoreWaveEngine] = {}

    def _get_lod_engine(self, lod_name: str) -> RTCoreWaveEngine:
        """Get or create an LOD engine variant.

        LOD engines share wave parameters with the primary engine
        but have their own mesh at a different resolution.
        """
        if lod_name not in self._lod_engines:
            res = self.resolutions[lod_name]

            if res == self.primary.mesh_resolution:
                # Same resolution as primary — just reuse it
                self._lod_engines[lod_name] = self.primary
            else:
                # Create a new engine at different resolution,
                # sharing the wave parameter tensors
                engine = RTCoreWaveEngine(
                    in_features=self.primary.in_features,
                    out_features=self.primary.out_features,
                    num_waves=self.primary.num_waves,
                    mesh_resolution=res,
                    geometry=self.primary.geometry,
                    bilinear=(res >= 64),  # No bilinear for very low-res drafts
                    tile_rows=min(64, self.primary.out_features),  # Smaller tiles for draft
                )

                # Share wave parameters (zero additional storage)
                engine.raw_frequencies = self.primary.raw_frequencies
                engine.raw_amplitudes = self.primary.raw_amplitudes
                engine.phases = self.primary.phases
                engine.raw_scale = self.primary.raw_scale
                engine.coeff_x = self.primary.coeff_x
                engine.coeff_y = self.primary.coeff_y

                self._lod_engines[lod_name] = engine

        return self._lod_engines[lod_name]

    def set_lod(self, lod_name: str):
        """Set the active LOD level.

        Args:
            lod_name: One of the resolution names (e.g. "draft", "standard").
        """
        if lod_name not in self.resolutions:
            raise ValueError(
                f"Unknown LOD '{lod_name}'. Available: {list(self.resolutions.keys())}"
            )
        self._active_lod = lod_name

    def forward(self, x: torch.Tensor, lod: str | None = None) -> torch.Tensor:
        """Forward pass at specified LOD.

        Args:
            x: Input tensor [batch, seq, in_features].
            lod: LOD to use (default: current active LOD).

        Returns:
            Output tensor [batch, seq, out_features].
        """
        lod = lod or self._active_lod
        engine = self._get_lod_engine(lod)
        return engine(x)

    def wave_health_loss(self, target_cv: float = 0.15) -> torch.Tensor:
        """Wave health loss (always from primary engine)."""
        return self.primary.wave_health_loss(target_cv)

    def wave_health_metrics(self) -> dict:
        """Wave health metrics (always from primary engine)."""
        return self.primary.wave_health_metrics()
