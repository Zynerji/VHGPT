"""VHGT RT Core Wave Engine.

The core wave field generator that uses NVIDIA RT cores for sampling.
Represents neural network weights as a 3D wave interference heightfield
and uses ray casting to sample weight values.

Key design: weights are NEVER fully materialized. Instead, the engine
streams small tiles of the weight matrix through a fixed-size buffer,
multiplying each tile against the input and accumulating. The tile buffer
is typically ~400 KB regardless of the projection size.

Weight generation flow:
    for each tile of output rows:
        RT cores generate [tile_rows, in_features] weights  (into tile buffer)
        tensor cores multiply tile against input             (standard matmul)
        accumulate into output                               (in-place add)
        tile buffer is reused for next tile                  (zero additional VRAM)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import warp as wp

from .kernels import (
    build_wave_heightfield_kernel,
    build_mesh_indices_kernel,
    rt_sample_weight_tile_kernel,
    rt_sample_weight_tile_bilinear_kernel,
)

# Tile size for streaming weight generation.
# 128 rows × in_features × 4 bytes ≈ 400 KB for 768-dim projections.
# Small enough to fit in L2 cache, large enough to amortize kernel launch.
DEFAULT_TILE_ROWS = 128


class RTCoreWaveEngine(nn.Module):
    """Wave engine that uses NVIDIA RT cores for wave field sampling.

    Architecture:
    1. Learnable wave parameters (freq, amp, phase) define a wave field
    2. Wave field mesh built ONCE at init - only Z values updated via GPU kernel
    3. RT cores sample weight TILES via ray casting (wp.mesh_query_ray)
    4. Each tile is immediately multiplied against input, then discarded
    5. Weights are NEVER fully materialized in VRAM

    VRAM usage per engine:
    - Wave params: ~5 KB (fixed, regardless of projection size)
    - Mesh: ~580 KB (fixed, depends on mesh_resolution only)
    - Tile buffer: tile_rows * in_features * 4 bytes (~400 KB typical)
    - Total: ~1 MB per engine (vs ~28 MB with full materialization for 768→2304)

    Args:
        in_features: Input dimension.
        out_features: Output dimension.
        num_waves: Number of wave components.
        mesh_resolution: Resolution of the heightfield mesh (NxN).
        geometry: Platonic solid for wave coefficients.
        bvh_refit_interval: Steps between BVH refits.
        bilinear: Use bilinear sampling (smoother gradients, 4x rays).
        tile_rows: Number of output rows per tile (default 128).
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        num_waves: int = 400,
        mesh_resolution: int = 128,
        geometry: str = "dodecahedron",
        bvh_refit_interval: int = 4,
        bilinear: bool = True,
        tile_rows: int = DEFAULT_TILE_ROWS,
    ):
        super().__init__()

        self.in_features = in_features
        self.out_features = out_features
        self.num_waves = num_waves
        self.mesh_resolution = mesh_resolution
        self.geometry = geometry
        self.bilinear = bilinear
        self.tile_rows = tile_rows

        # Parameter bounds
        self.freq_min, self.freq_max = 0.5, 8.0
        self.min_amplitude = 0.1
        self.min_scale = 0.01

        # Get geometry vertices for wave coefficients
        vertices = self._get_geometry_vertices(geometry)
        n_verts = len(vertices)

        # Waves distributed across vertex pairs
        self.waves_per_pair = max(1, num_waves // (n_verts * n_verts))
        self.actual_waves = self.waves_per_pair * n_verts * n_verts

        # Learnable parameters
        self.raw_frequencies = nn.Parameter(torch.zeros(self.actual_waves))
        self.raw_amplitudes = nn.Parameter(torch.randn(self.actual_waves) * 0.3)
        self.phases = nn.Parameter(torch.rand(self.actual_waves) * 2 * np.pi)
        self.raw_scale = nn.Parameter(torch.tensor(0.0))

        # Precompute wave direction coefficients from geometry
        coeff_x, coeff_y = self._compute_wave_coefficients(vertices)
        self.register_buffer("coeff_x", torch.tensor(coeff_x, dtype=torch.float32))
        self.register_buffer("coeff_y", torch.tensor(coeff_y, dtype=torch.float32))

        # Initialize frequencies with golden ratio spread
        self._init_frequencies()

        # Mesh state - built ONCE, vertices updated in-place
        self.mesh = None
        self.wp_vertices = None
        self.wp_indices = None
        self._mesh_initialized = False

        # BVH refit optimization
        self.refit_interval = bvh_refit_interval
        self._forward_count = 0

    def _get_geometry_vertices(self, geometry: str) -> np.ndarray:
        """Get normalized vertices for Platonic solid geometry."""
        PHI = (1 + np.sqrt(5)) / 2

        if geometry == "icosahedron":
            verts = []
            for s1 in [1, -1]:
                for s2 in [1, -1]:
                    verts.append([0, s1, s2 * PHI])
                    verts.append([s1, s2 * PHI, 0])
                    verts.append([s2 * PHI, 0, s1])
            verts = np.array(verts, dtype=np.float32)
            verts = verts / np.linalg.norm(verts[0])
            return verts

        elif geometry == "cube":
            verts = []
            for x in [-1, 1]:
                for y in [-1, 1]:
                    for z in [-1, 1]:
                        verts.append([x, y, z])
            verts = np.array(verts, dtype=np.float32)
            verts = verts / np.linalg.norm(verts[0])
            return verts

        elif geometry == "dodecahedron":
            cube = np.array([
                [1, 1, 1], [1, 1, -1], [1, -1, 1], [1, -1, -1],
                [-1, 1, 1], [-1, 1, -1], [-1, -1, 1], [-1, -1, -1],
            ], dtype=np.float32)
            rect1 = np.array([
                [0, PHI, 1 / PHI], [0, PHI, -1 / PHI],
                [0, -PHI, 1 / PHI], [0, -PHI, -1 / PHI],
            ], dtype=np.float32)
            rect2 = np.array([
                [1 / PHI, 0, PHI], [-1 / PHI, 0, PHI],
                [1 / PHI, 0, -PHI], [-1 / PHI, 0, -PHI],
            ], dtype=np.float32)
            rect3 = np.array([
                [PHI, 1 / PHI, 0], [PHI, -1 / PHI, 0],
                [-PHI, 1 / PHI, 0], [-PHI, -1 / PHI, 0],
            ], dtype=np.float32)
            verts = np.vstack([cube, rect1, rect2, rect3])
            norms = np.linalg.norm(verts, axis=1, keepdims=True)
            verts = verts / norms
            return verts

        else:
            raise ValueError(f"Unknown geometry: {geometry}")

    def _compute_wave_coefficients(self, vertices: np.ndarray):
        """Compute wave direction coefficients from vertex pairs."""
        n = len(vertices)
        coeff_x = []
        coeff_y = []

        for i in range(n):
            for j in range(n):
                v1 = vertices[i]
                v2 = vertices[j]
                dot = np.dot(v1, v2)
                cx = v1[0] + v2[0] * dot
                cy = v1[1] + v2[1] * dot

                for _ in range(self.waves_per_pair):
                    coeff_x.append(cx)
                    coeff_y.append(cy)

        return np.array(coeff_x, dtype=np.float32), np.array(coeff_y, dtype=np.float32)

    def _init_frequencies(self):
        """Initialize frequencies with golden ratio spread for diversity."""
        PHI = (1 + np.sqrt(5)) / 2
        with torch.no_grad():
            init_freqs = torch.tensor([
                self.freq_min + (self.freq_max - self.freq_min) * ((i * PHI) % 1.0)
                for i in range(self.actual_waves)
            ], dtype=torch.float32)

            normalized = (init_freqs - self.freq_min) / (self.freq_max - self.freq_min)
            normalized = normalized.clamp(0.01, 0.99)
            self.raw_frequencies.copy_(torch.log(normalized / (1 - normalized)))

    def get_frequencies(self) -> torch.Tensor:
        """Get bounded frequencies from raw parameters."""
        return self.freq_min + torch.sigmoid(self.raw_frequencies) * (self.freq_max - self.freq_min)

    def get_amplitudes(self) -> torch.Tensor:
        """Get positive amplitudes from raw parameters."""
        return F.softplus(self.raw_amplitudes) + self.min_amplitude

    def get_scale(self) -> torch.Tensor:
        """Get positive scale from raw parameter."""
        return F.softplus(self.raw_scale) + self.min_scale

    def _init_mesh(self):
        """Initialize mesh structure ONCE. Called on first forward pass."""
        n_vertices = self.mesh_resolution * self.mesh_resolution
        n_cells = (self.mesh_resolution - 1) * (self.mesh_resolution - 1)
        n_indices = n_cells * 6

        # Pre-allocate warp arrays for coefficients
        self._wp_coeff_x = wp.from_torch(self.coeff_x.contiguous())
        self._wp_coeff_y = wp.from_torch(self.coeff_y.contiguous())

        # Allocate persistent GPU buffers
        self.wp_vertices = wp.zeros(n_vertices, dtype=wp.vec3, device="cuda:0")
        self.wp_indices = wp.zeros(n_indices, dtype=wp.int32, device="cuda:0")

        # Build indices (topology never changes)
        wp.launch(
            build_mesh_indices_kernel,
            dim=(self.mesh_resolution - 1, self.mesh_resolution - 1),
            inputs=[self.mesh_resolution, self.wp_indices],
            device="cuda:0",
        )

        # Initial vertex positions
        self._update_vertices()

        # Create mesh ONCE
        self.mesh = wp.Mesh(points=self.wp_vertices, indices=self.wp_indices)

        # Pre-allocate tile buffer (the ONLY weight buffer — small and fixed)
        actual_tile = min(self.tile_rows, self.out_features)
        self._wp_tile = wp.zeros(
            (actual_tile, self.in_features),
            dtype=wp.float32,
            device="cuda:0",
        )

        self._mesh_initialized = True

    def _update_vertices(self):
        """Update vertex Z values from current wave parameters. All GPU."""
        freqs = self.get_frequencies()
        amps = self.get_amplitudes()

        # Zero-copy buffer fusion
        wp_freqs = wp.from_torch(freqs.contiguous().detach())
        wp_amps = wp.from_torch(amps.contiguous().detach())
        wp_phases = wp.from_torch(self.phases.contiguous().detach())

        wp.launch(
            build_wave_heightfield_kernel,
            dim=(self.mesh_resolution, self.mesh_resolution),
            inputs=[
                wp_freqs, wp_amps, wp_phases,
                self._wp_coeff_x, self._wp_coeff_y,
                self.actual_waves, self.mesh_resolution,
                self.wp_vertices,
            ],
            device="cuda:0",
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass using tiled streaming RT core weight generation.

        Weights are NEVER fully materialized. Instead:
        1. Generate a tile of [tile_rows, in_features] weights via RT cores
        2. Multiply tile against input using tensor cores (F.linear)
        3. Accumulate into output
        4. Reuse tile buffer for next tile

        Total weight VRAM = tile_rows * in_features * 4 bytes (~400 KB)
        regardless of the projection size.

        Args:
            x: Input tensor [batch, seq, in_features].

        Returns:
            Output tensor [batch, seq, out_features].
        """
        if not self._mesh_initialized:
            self._init_mesh()

        scale = self.get_scale()

        # Update vertex Z values (GPU kernel, no CPU sync)
        self._update_vertices()

        # Refit BVH only every N steps
        self._forward_count += 1
        if self._forward_count % self.refit_interval == 0:
            self.mesh.refit()

        # Select sampling kernel
        sample_kernel = (
            rt_sample_weight_tile_bilinear_kernel if self.bilinear
            else rt_sample_weight_tile_kernel
        )

        # Flatten batch/seq dims for matmul: [B, T, in] -> [B*T, in]
        orig_shape = x.shape[:-1]
        x_flat = x.reshape(-1, self.in_features)

        # Allocate output
        output = torch.zeros(
            x_flat.shape[0], self.out_features,
            device=x.device, dtype=x.dtype,
        )

        # Stream weight tiles through fixed-size buffer
        tile_size = min(self.tile_rows, self.out_features)
        for tile_start in range(0, self.out_features, tile_size):
            tile_end = min(tile_start + tile_size, self.out_features)
            actual_rows = tile_end - tile_start

            # RT cores generate this tile of the weight matrix
            wp.launch(
                sample_kernel,
                dim=(actual_rows, self.in_features),
                inputs=[
                    self.mesh.id,
                    tile_start,
                    actual_rows,
                    self.out_features,
                    self.in_features,
                    scale.item(),
                    self._wp_tile,
                ],
                device="cuda:0",
            )

            # Zero-copy tile to torch, then tensor core matmul
            W_tile = wp.to_torch(self._wp_tile)[:actual_rows]

            # Tensor cores: [B*T, in] × [tile_rows, in].T -> [B*T, tile_rows]
            output[:, tile_start:tile_end] = x_flat @ W_tile.T

        # Restore original batch/seq shape
        return output.reshape(*orig_shape, self.out_features)

    def tile_buffer_bytes(self) -> int:
        """VRAM used by the tile buffer (the only weight buffer)."""
        actual_tile = min(self.tile_rows, self.out_features)
        return actual_tile * self.in_features * 4

    def wave_health_metrics(self) -> dict:
        """Compute wave health metrics for monitoring."""
        freqs = self.get_frequencies()
        amps = self.get_amplitudes()

        return {
            "freq_mean": freqs.mean().item(),
            "freq_std": freqs.std().item(),
            "freq_min": freqs.min().item(),
            "freq_max": freqs.max().item(),
            "amp_mean": amps.mean().item(),
            "amp_std": amps.std().item(),
            "amp_cv": (amps.std() / (amps.mean() + 1e-6)).item(),
            "phase_std": self.phases.std().item(),
            "scale": self.get_scale().item(),
        }

    def wave_health_loss(self, target_cv: float = 0.15) -> torch.Tensor:
        """Compute regularization loss for wave health.

        Encourages amplitude diversity, frequency spread, and phase coverage.

        Args:
            target_cv: Target coefficient of variation for amplitudes.

        Returns:
            Regularization loss tensor.
        """
        freqs = self.get_frequencies()
        amps = self.get_amplitudes()

        # Amplitude CV regularization
        amp_cv = amps.std() / (amps.mean() + 1e-6)
        cv_loss = (amp_cv - target_cv).pow(2)

        # Frequency diversity
        freq_var = freqs.var()
        freq_loss = 1.0 / (freq_var + 0.1)

        # Phase diversity
        phases_mod = self.phases % (2 * np.pi)
        near_zero = (phases_mod.abs() < 0.3).float().sum()
        near_2pi = ((phases_mod - 2 * np.pi).abs() < 0.3).float().sum()
        phase_cluster = (near_zero + near_2pi) / len(phases_mod)
        phase_loss = torch.clamp(phase_cluster - 0.15, min=0) * 5.0

        return 0.01 * (cv_loss + freq_loss + phase_loss)
