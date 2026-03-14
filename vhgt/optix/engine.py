"""OptiX 9.0 RT Core Engine — drop-in replacement for Warp-based RTCoreWaveEngine.

Uses native OptiX API for:
- Hardware BVH traversal and ray-mesh intersection (RT cores)
- Shader Execution Reordering (SER) for cache-coherent ray batching
- Tiled streaming weight generation (training, batch > 1)
- Fused RT-linear projection (inference, batch = 1, zero weight buffer)

Zero-copy interop with PyTorch: all device pointers come from
PyTorch tensors, shared CUDA context with torch.
"""

import os
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

# Load the compiled OptiX extension
_EXT_DIR = os.path.dirname(os.path.abspath(__file__))
_PTX_PATH = os.path.join(_EXT_DIR, "programs.optixir")

try:
    from vhgt.optix import vhgt_optix_ext as _ext
    _OPTIX_AVAILABLE = True
except ImportError:
    _OPTIX_AVAILABLE = False

_INITIALIZED = False

DEFAULT_TILE_ROWS = 128


def _ensure_initialized():
    """Initialize the OptiX context (singleton, first call only)."""
    global _INITIALIZED
    if _INITIALIZED:
        return
    if not _OPTIX_AVAILABLE:
        raise RuntimeError(
            "vhgt_optix_ext not found. Build with: cd vhgt/optix && bash install.sh"
        )
    if not os.path.exists(_PTX_PATH):
        raise RuntimeError(f"OptiX IR file not found: {_PTX_PATH}")
    _ext.init(_PTX_PATH)
    _INITIALIZED = True


class OptiXRTCoreEngine(nn.Module):
    """RT Core wave engine using native OptiX 9.0.

    Drop-in replacement for RTCoreWaveEngine. Same learnable parameters
    (frequencies, amplitudes, phases, scale), same forward signature,
    same wave health API.

    Two execution paths:
    - Training (batch > 1): Tiled streaming with SER. Weight tiles generated
      by RT cores, multiplied by tensor cores. Tile buffer ~400 KB.
    - Inference (batch = 1): Fused RT-linear. Each thread generates weights
      and accumulates dot product in registers. Zero weight buffer.

    Args:
        in_features: Input dimension.
        out_features: Output dimension.
        num_waves: Number of wave components.
        mesh_resolution: Heightfield grid resolution (NxN).
        geometry: Platonic solid for wave directions.
        bvh_refit_interval: Steps between BVH refits.
        tile_rows: Rows per weight tile (training mode).
        use_ser: Enable Shader Execution Reordering.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        num_waves: int = 400,
        mesh_resolution: int = 128,
        geometry: str = "dodecahedron",
        bvh_refit_interval: int = 4,
        tile_rows: int = DEFAULT_TILE_ROWS,
        use_ser: bool = True,
    ):
        super().__init__()

        _ensure_initialized()

        self.in_features = in_features
        self.out_features = out_features
        self.num_waves = num_waves
        self.mesh_resolution = mesh_resolution
        self.geometry = geometry
        self.tile_rows = tile_rows
        self.use_ser = use_ser and _ext.has_ser()

        # Parameter bounds
        self.freq_min, self.freq_max = 0.5, 8.0
        self.min_amplitude = 0.1
        self.min_scale = 0.01

        # Geometry vertices and wave coefficients
        vertices = self._get_geometry_vertices(geometry)
        n_verts = len(vertices)
        self.waves_per_pair = max(1, num_waves // (n_verts * n_verts))
        self.actual_waves = self.waves_per_pair * n_verts * n_verts

        # Learnable parameters
        self.raw_frequencies = nn.Parameter(torch.zeros(self.actual_waves))
        self.raw_amplitudes = nn.Parameter(torch.randn(self.actual_waves) * 0.3)
        self.phases = nn.Parameter(torch.rand(self.actual_waves) * 2 * np.pi)
        self.raw_scale = nn.Parameter(torch.tensor(0.0))

        # Wave direction coefficients
        coeff_x, coeff_y = self._compute_wave_coefficients(vertices)
        self.register_buffer("coeff_x", torch.tensor(coeff_x, dtype=torch.float32))
        self.register_buffer("coeff_y", torch.tensor(coeff_y, dtype=torch.float32))

        # Initialize frequencies
        self._init_frequencies()

        # OptiX heightfield (created on first forward pass)
        self._heightfield = None
        self._mesh_built = False

        # BVH refit tracking
        self.refit_interval = bvh_refit_interval
        self._forward_count = 0

        # Tile buffer (pre-allocated on first use)
        self._tile_buffer = None

    # === Geometry (same as Warp engine) ===

    def _get_geometry_vertices(self, geometry: str) -> np.ndarray:
        PHI = (1 + np.sqrt(5)) / 2
        if geometry == "icosahedron":
            verts = []
            for s1 in [1, -1]:
                for s2 in [1, -1]:
                    verts.append([0, s1, s2 * PHI])
                    verts.append([s1, s2 * PHI, 0])
                    verts.append([s2 * PHI, 0, s1])
            verts = np.array(verts, dtype=np.float32)
            return verts / np.linalg.norm(verts[0])
        elif geometry == "cube":
            verts = []
            for x in [-1, 1]:
                for y in [-1, 1]:
                    for z in [-1, 1]:
                        verts.append([x, y, z])
            verts = np.array(verts, dtype=np.float32)
            return verts / np.linalg.norm(verts[0])
        elif geometry == "dodecahedron":
            cube = np.array([
                [1,1,1],[1,1,-1],[1,-1,1],[1,-1,-1],
                [-1,1,1],[-1,1,-1],[-1,-1,1],[-1,-1,-1],
            ], dtype=np.float32)
            rect1 = np.array([
                [0,PHI,1/PHI],[0,PHI,-1/PHI],[0,-PHI,1/PHI],[0,-PHI,-1/PHI],
            ], dtype=np.float32)
            rect2 = np.array([
                [1/PHI,0,PHI],[-1/PHI,0,PHI],[1/PHI,0,-PHI],[-1/PHI,0,-PHI],
            ], dtype=np.float32)
            rect3 = np.array([
                [PHI,1/PHI,0],[PHI,-1/PHI,0],[-PHI,1/PHI,0],[-PHI,-1/PHI,0],
            ], dtype=np.float32)
            verts = np.vstack([cube, rect1, rect2, rect3])
            return verts / np.linalg.norm(verts, axis=1, keepdims=True)
        else:
            raise ValueError(f"Unknown geometry: {geometry}")

    def _compute_wave_coefficients(self, vertices):
        n = len(vertices)
        coeff_x, coeff_y = [], []
        for i in range(n):
            for j in range(n):
                v1, v2 = vertices[i], vertices[j]
                dot = np.dot(v1, v2)
                cx = v1[0] + v2[0] * dot
                cy = v1[1] + v2[1] * dot
                for _ in range(self.waves_per_pair):
                    coeff_x.append(cx)
                    coeff_y.append(cy)
        return np.array(coeff_x, np.float32), np.array(coeff_y, np.float32)

    def _init_frequencies(self):
        PHI = (1 + np.sqrt(5)) / 2
        with torch.no_grad():
            init_freqs = torch.tensor([
                self.freq_min + (self.freq_max - self.freq_min) * ((i * PHI) % 1.0)
                for i in range(self.actual_waves)
            ], dtype=torch.float32)
            normalized = ((init_freqs - self.freq_min) / (self.freq_max - self.freq_min)).clamp(0.01, 0.99)
            self.raw_frequencies.copy_(torch.log(normalized / (1 - normalized)))

    # === Parameter accessors ===

    def get_frequencies(self) -> torch.Tensor:
        return self.freq_min + torch.sigmoid(self.raw_frequencies) * (self.freq_max - self.freq_min)

    def get_amplitudes(self) -> torch.Tensor:
        return F.softplus(self.raw_amplitudes) + self.min_amplitude

    def get_scale(self) -> torch.Tensor:
        return F.softplus(self.raw_scale) + self.min_scale

    # === OptiX heightfield management ===

    def _ensure_heightfield(self):
        """Build or update the OptiX heightfield from current wave params."""
        freqs = self.get_frequencies().contiguous().detach()
        amps = self.get_amplitudes().contiguous().detach()
        phases = self.phases.contiguous().detach()
        cx = self.coeff_x.contiguous()
        cy = self.coeff_y.contiguous()

        if self._heightfield is None:
            self._heightfield = _ext.Heightfield()
            self._heightfield.build(freqs, amps, phases, cx, cy, self.mesh_resolution)
            self._mesh_built = True
        else:
            self._forward_count += 1
            refit = (self._forward_count % self.refit_interval == 0)
            self._heightfield.update(freqs, amps, phases, cx, cy, refit)

    def _ensure_tile_buffer(self):
        """Allocate tile buffer on first use."""
        if self._tile_buffer is None:
            actual_tile = min(self.tile_rows, self.out_features)
            self._tile_buffer = torch.zeros(
                actual_tile, self.in_features,
                device="cuda", dtype=torch.float32,
            )

    # === Forward pass ===

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass using OptiX RT core weight generation.

        Automatically selects execution path:
        - Batch > 1 or training: Tiled streaming (RT cores generate tiles,
          tensor cores multiply against batch)
        - Batch = 1: Fused RT-linear (zero weight buffer, weights in registers)

        Args:
            x: Input tensor [batch, seq, in_features].

        Returns:
            Output tensor [batch, seq, out_features].
        """
        self._ensure_heightfield()
        scale = self.get_scale().item()

        orig_shape = x.shape[:-1]
        x_flat = x.reshape(-1, self.in_features).contiguous()
        batch_total = x_flat.shape[0]

        # Select execution path
        if batch_total == 1 and not self.training:
            # Fused path: zero buffer, weights in registers
            output = torch.zeros(1, self.out_features, device=x.device, dtype=torch.float32)
            self._heightfield.fused_linear(
                x_flat[0], output[0],
                self.out_features, self.in_features, scale,
            )
        else:
            # Tiled streaming path: RT cores → tile buffer → tensor core matmul
            self._ensure_tile_buffer()
            output = torch.zeros(
                batch_total, self.out_features,
                device=x.device, dtype=x.dtype,
            )

            tile_size = min(self.tile_rows, self.out_features)
            for tile_start in range(0, self.out_features, tile_size):
                tile_end = min(tile_start + tile_size, self.out_features)
                actual_rows = tile_end - tile_start

                # RT cores generate this weight tile
                self._heightfield.generate_tile(
                    self._tile_buffer, tile_start, actual_rows,
                    self.out_features, self.in_features, scale,
                    self.use_ser,
                )

                # Tensor cores: [batch, in] × [tile_rows, in].T → [batch, tile_rows]
                W_tile = self._tile_buffer[:actual_rows]
                output[:, tile_start:tile_end] = x_flat.float() @ W_tile.T

        return output.reshape(*orig_shape, self.out_features).to(x.dtype)

    # === Wave health (same as Warp engine) ===

    def wave_health_metrics(self) -> dict:
        freqs = self.get_frequencies()
        amps = self.get_amplitudes()
        return {
            "freq_mean": freqs.mean().item(),
            "freq_std": freqs.std().item(),
            "amp_mean": amps.mean().item(),
            "amp_cv": (amps.std() / (amps.mean() + 1e-6)).item(),
            "phase_std": self.phases.std().item(),
            "scale": self.get_scale().item(),
        }

    def wave_health_loss(self, target_cv: float = 0.15) -> torch.Tensor:
        freqs = self.get_frequencies()
        amps = self.get_amplitudes()

        amp_cv = amps.std() / (amps.mean() + 1e-6)
        cv_loss = (amp_cv - target_cv).pow(2)
        freq_loss = 1.0 / (freqs.var() + 0.1)
        phases_mod = self.phases % (2 * np.pi)
        near_edges = ((phases_mod.abs() < 0.3).float().sum() +
                      ((phases_mod - 2 * np.pi).abs() < 0.3).float().sum())
        phase_loss = torch.clamp(near_edges / len(phases_mod) - 0.15, min=0) * 5.0

        return 0.01 * (cv_loss + freq_loss + phase_loss)
