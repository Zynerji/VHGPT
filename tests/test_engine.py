"""Tests for RT Core wave engine."""

import pytest
import numpy as np

# These tests can run on CPU by testing the non-RT-core components.
# Full RT core tests require a CUDA GPU with RT cores.

from vhgt.config import WaveConfig, ModelConfig


class TestWaveConfig:
    def test_default_config(self):
        cfg = WaveConfig()
        assert cfg.num_waves == 400
        assert cfg.geometry == "dodecahedron"
        assert cfg.mesh_resolution == 128
        assert cfg.bvh_refit_interval == 4
        assert cfg.bilinear_sampling is True

    def test_icosahedron_config(self):
        cfg = WaveConfig(geometry="icosahedron", num_waves=144)
        assert cfg.num_waves == 144
        assert cfg.geometry == "icosahedron"


class TestModelConfig:
    def test_small_preset(self):
        from vhgt.config import CONFIGS
        cfg = CONFIGS["small"]
        assert cfg.n_layer == 12
        assert cfg.n_head == 12
        assert cfg.n_embd == 768
        assert cfg.vocab_size == 50304

    def test_medium_preset(self):
        from vhgt.config import CONFIGS
        cfg = CONFIGS["medium"]
        assert cfg.n_layer == 24
        assert cfg.n_head == 16
        assert cfg.n_embd == 1024

    def test_all_presets_exist(self):
        from vhgt.config import CONFIGS
        assert "small" in CONFIGS
        assert "medium" in CONFIGS
        assert "large" in CONFIGS
        assert "xl" in CONFIGS

    def test_head_dim_divides_evenly(self):
        from vhgt.config import CONFIGS
        for name, cfg in CONFIGS.items():
            assert cfg.n_embd % cfg.n_head == 0, f"{name}: n_embd must be divisible by n_head"


@pytest.mark.skipif(
    not hasattr(__builtins__, '__import__') or True,  # Skip on systems without warp
    reason="Geometry tests require warp-lang"
)
class TestGeometryVertices:
    """Test Platonic solid vertex generation (requires warp import)."""
    pass


try:
    from vhgt.rtcore.engine import RTCoreWaveEngine
    _HAS_WARP = True
except ImportError:
    _HAS_WARP = False


@pytest.mark.skipif(not _HAS_WARP, reason="warp-lang not installed")
class TestGeometryVerticesGPU:
    """Test Platonic solid vertex generation (requires warp)."""

    def test_icosahedron_vertices(self):
        engine = RTCoreWaveEngine.__new__(RTCoreWaveEngine)
        verts = engine._get_geometry_vertices("icosahedron")
        assert verts.shape == (12, 3)
        norms = np.linalg.norm(verts, axis=1)
        np.testing.assert_allclose(norms, norms[0], atol=1e-5)

    def test_cube_vertices(self):
        engine = RTCoreWaveEngine.__new__(RTCoreWaveEngine)
        verts = engine._get_geometry_vertices("cube")
        assert verts.shape == (8, 3)

    def test_dodecahedron_vertices(self):
        engine = RTCoreWaveEngine.__new__(RTCoreWaveEngine)
        verts = engine._get_geometry_vertices("dodecahedron")
        assert verts.shape == (20, 3)
        norms = np.linalg.norm(verts, axis=1)
        np.testing.assert_allclose(norms, 1.0, atol=1e-5)

    def test_unknown_geometry_raises(self):
        engine = RTCoreWaveEngine.__new__(RTCoreWaveEngine)
        with pytest.raises(ValueError, match="Unknown geometry"):
            engine._get_geometry_vertices("tetrahedron")

    def test_wave_coefficients_shape(self):
        engine = RTCoreWaveEngine.__new__(RTCoreWaveEngine)
        engine.waves_per_pair = 1
        verts = engine._get_geometry_vertices("icosahedron")
        cx, cy = engine._compute_wave_coefficients(verts)
        assert len(cx) == 144
        assert len(cy) == 144
