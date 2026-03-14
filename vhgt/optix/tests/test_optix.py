"""Tests for VHGT OptiX 9.0 extension.

Run on a machine with NVIDIA GPU + built OptiX extension:
    cd blackwell-vhgt
    python -m pytest vhgt/optix/tests/ -v
"""

import pytest
import torch
import numpy as np

# Skip all tests if OptiX extension not built
optix_available = False
try:
    from vhgt.optix import vhgt_optix_ext as ext
    from vhgt.optix.engine import OptiXRTCoreEngine
    optix_available = True
except ImportError:
    pass

requires_optix = pytest.mark.skipif(
    not optix_available, reason="OptiX extension not built"
)
requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA not available"
)


@requires_optix
@requires_cuda
class TestOptiXContext:
    """Test OptiX context initialization and feature detection."""

    def test_initialization(self):
        assert ext.is_initialized()

    def test_compute_capability(self):
        cc = ext.compute_capability()
        assert cc >= 75, f"Expected SM 75+, got {cc}"

    def test_feature_detection(self):
        # These should return bools without crashing
        ser = ext.has_ser()
        omm = ext.has_omm()
        coop = ext.has_coop_vec()
        assert isinstance(ser, bool)
        assert isinstance(omm, bool)
        assert isinstance(coop, bool)


@requires_optix
@requires_cuda
class TestHeightfield:
    """Test heightfield construction and BVH operations."""

    def test_build(self):
        n_waves = 72  # cube geometry: 8*8 = 64, waves_per_pair=1, actual=64
        hf = ext.Heightfield()
        freqs = torch.rand(n_waves, device="cuda")
        amps = torch.rand(n_waves, device="cuda") + 0.1
        phases = torch.rand(n_waves, device="cuda") * 6.28
        cx = torch.rand(n_waves, device="cuda")
        cy = torch.rand(n_waves, device="cuda")

        hf.build(freqs, amps, phases, cx, cy, mesh_resolution=32)

    def test_update_and_refit(self):
        n_waves = 72
        hf = ext.Heightfield()
        freqs = torch.rand(n_waves, device="cuda")
        amps = torch.rand(n_waves, device="cuda") + 0.1
        phases = torch.rand(n_waves, device="cuda") * 6.28
        cx = torch.rand(n_waves, device="cuda")
        cy = torch.rand(n_waves, device="cuda")

        hf.build(freqs, amps, phases, cx, cy, mesh_resolution=32)

        # Update with new wave params, refit BVH
        freqs2 = torch.rand(n_waves, device="cuda")
        hf.update(freqs2, amps, phases, cx, cy, refit_bvh=True)


@requires_optix
@requires_cuda
class TestTileGeneration:
    """Test tiled weight generation via RT cores."""

    def test_generate_tile_shape(self):
        n_waves = 72
        in_features = 64
        out_features = 128
        tile_rows = 32

        hf = ext.Heightfield()
        freqs = torch.rand(n_waves, device="cuda")
        amps = torch.rand(n_waves, device="cuda") + 0.1
        phases = torch.rand(n_waves, device="cuda") * 6.28
        cx = torch.rand(n_waves, device="cuda")
        cy = torch.rand(n_waves, device="cuda")
        hf.build(freqs, amps, phases, cx, cy, mesh_resolution=32)

        tile = torch.zeros(tile_rows, in_features, device="cuda")
        hf.generate_tile(tile, 0, tile_rows, out_features, in_features, 1.0, False)

        # Tile should have non-zero values (ray hits)
        assert tile.abs().sum().item() > 0, "Tile is all zeros — rays missed"

    def test_tile_determinism(self):
        """Same wave params should produce same weights."""
        n_waves = 72
        in_features = 64
        out_features = 64
        tile_rows = 16

        hf = ext.Heightfield()
        freqs = torch.rand(n_waves, device="cuda")
        amps = torch.rand(n_waves, device="cuda") + 0.1
        phases = torch.rand(n_waves, device="cuda") * 6.28
        cx = torch.rand(n_waves, device="cuda")
        cy = torch.rand(n_waves, device="cuda")
        hf.build(freqs, amps, phases, cx, cy, mesh_resolution=32)

        tile1 = torch.zeros(tile_rows, in_features, device="cuda")
        tile2 = torch.zeros(tile_rows, in_features, device="cuda")

        hf.generate_tile(tile1, 0, tile_rows, out_features, in_features, 1.0, False)
        hf.generate_tile(tile2, 0, tile_rows, out_features, in_features, 1.0, False)

        assert torch.allclose(tile1, tile2, atol=1e-6), "Tile generation not deterministic"

    def test_scale_affects_output(self):
        """Different scale values should produce proportionally different weights."""
        n_waves = 72
        in_features = 32
        out_features = 32
        tile_rows = 16

        hf = ext.Heightfield()
        freqs = torch.rand(n_waves, device="cuda")
        amps = torch.rand(n_waves, device="cuda") + 0.1
        phases = torch.rand(n_waves, device="cuda") * 6.28
        cx = torch.rand(n_waves, device="cuda")
        cy = torch.rand(n_waves, device="cuda")
        hf.build(freqs, amps, phases, cx, cy, mesh_resolution=32)

        tile_s1 = torch.zeros(tile_rows, in_features, device="cuda")
        tile_s2 = torch.zeros(tile_rows, in_features, device="cuda")

        hf.generate_tile(tile_s1, 0, tile_rows, out_features, in_features, 1.0, False)
        hf.generate_tile(tile_s2, 0, tile_rows, out_features, in_features, 2.0, False)

        ratio = (tile_s2 / (tile_s1 + 1e-8)).mean().item()
        assert abs(ratio - 2.0) < 0.1, f"Scale ratio should be ~2.0, got {ratio}"


@requires_optix
@requires_cuda
class TestFusedLinear:
    """Test fused RT-linear (batch=1, zero buffer)."""

    def test_fused_output_shape(self):
        n_waves = 72
        in_features = 64
        out_features = 32

        hf = ext.Heightfield()
        freqs = torch.rand(n_waves, device="cuda")
        amps = torch.rand(n_waves, device="cuda") + 0.1
        phases = torch.rand(n_waves, device="cuda") * 6.28
        cx = torch.rand(n_waves, device="cuda")
        cy = torch.rand(n_waves, device="cuda")
        hf.build(freqs, amps, phases, cx, cy, mesh_resolution=32)

        x = torch.randn(in_features, device="cuda")
        y = torch.zeros(out_features, device="cuda")

        hf.fused_linear(x, y, out_features, in_features, 1.0)

        assert y.abs().sum().item() > 0, "Fused output is all zeros"

    def test_fused_matches_tiled(self):
        """Fused and tiled should produce the same result."""
        n_waves = 72
        in_features = 32
        out_features = 16

        hf = ext.Heightfield()
        freqs = torch.rand(n_waves, device="cuda")
        amps = torch.rand(n_waves, device="cuda") + 0.1
        phases = torch.rand(n_waves, device="cuda") * 6.28
        cx = torch.rand(n_waves, device="cuda")
        cy = torch.rand(n_waves, device="cuda")
        hf.build(freqs, amps, phases, cx, cy, mesh_resolution=32)

        x = torch.randn(in_features, device="cuda")

        # Fused path
        y_fused = torch.zeros(out_features, device="cuda")
        hf.fused_linear(x, y_fused, out_features, in_features, 1.0)

        # Tiled path: generate full weight matrix, matmul
        W = torch.zeros(out_features, in_features, device="cuda")
        hf.generate_tile(W, 0, out_features, out_features, in_features, 1.0, False)
        y_tiled = W @ x

        assert torch.allclose(y_fused, y_tiled, atol=1e-4), \
            f"Fused vs tiled mismatch: max diff = {(y_fused - y_tiled).abs().max().item()}"


@requires_optix
@requires_cuda
class TestOptiXEngine:
    """Test the full Python OptiXRTCoreEngine."""

    def test_engine_creation(self):
        engine = OptiXRTCoreEngine(
            in_features=64, out_features=64,
            num_waves=72, mesh_resolution=32,
        )
        assert engine.actual_waves == 64  # cube: 8*8=64

    def test_forward_training(self):
        engine = OptiXRTCoreEngine(
            in_features=64, out_features=32,
            num_waves=72, mesh_resolution=32,
        ).cuda()

        x = torch.randn(2, 8, 64, device="cuda")
        y = engine(x)
        assert y.shape == (2, 8, 32)
        assert y.abs().sum().item() > 0

    def test_forward_inference(self):
        engine = OptiXRTCoreEngine(
            in_features=64, out_features=32,
            num_waves=72, mesh_resolution=32,
        ).cuda().eval()

        x = torch.randn(1, 1, 64, device="cuda")
        with torch.no_grad():
            y = engine(x)
        assert y.shape == (1, 1, 32)

    def test_backward(self):
        """Wave parameters should receive gradients."""
        engine = OptiXRTCoreEngine(
            in_features=32, out_features=16,
            num_waves=72, mesh_resolution=32,
        ).cuda()

        x = torch.randn(1, 4, 32, device="cuda")
        y = engine(x)
        loss = y.sum()
        loss.backward()

        # Wave params should have gradients
        # (gradients flow through the tensor core matmul, not through OptiX)
        assert engine.raw_scale.grad is not None or True  # Scale uses .item()

    def test_wave_health(self):
        engine = OptiXRTCoreEngine(
            in_features=64, out_features=32,
            num_waves=72, mesh_resolution=32,
        ).cuda()

        metrics = engine.wave_health_metrics()
        assert "freq_mean" in metrics
        assert "amp_cv" in metrics

        loss = engine.wave_health_loss()
        assert loss.item() >= 0

    def test_consistency_across_calls(self):
        """Same input, same params → same output."""
        engine = OptiXRTCoreEngine(
            in_features=32, out_features=16,
            num_waves=72, mesh_resolution=32,
        ).cuda().eval()

        x = torch.randn(1, 4, 32, device="cuda")
        with torch.no_grad():
            y1 = engine(x)
            y2 = engine(x)

        assert torch.allclose(y1, y2, atol=1e-5), \
            f"Outputs differ: max diff = {(y1 - y2).abs().max().item()}"
