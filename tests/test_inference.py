"""Tests for inference pipeline (CPU-only, no RT cores)."""

import pytest
import torch


class TestInferenceEngine:
    """Test inference engine construction (actual generation requires GPU)."""

    @pytest.mark.skipif(
        not torch.cuda.is_available(),
        reason="VHGTInferenceEngine requires CUDA + warp-lang"
    )
    def test_engine_import(self):
        from vhgt.inference.engine import VHGTInferenceEngine
        assert VHGTInferenceEngine is not None

    def test_ngram_integration(self):
        """Test that ngram cache integrates with engine."""
        from vhgt.inference.ngram_cache import NgramPatternCache

        cache = NgramPatternCache(max_size=1000)

        # Simulate token generation
        generated = [1, 2, 3, 4, 5, 1, 2, 3, 4, 5]
        cache.observe(generated)

        # Should predict continuation
        preds = cache.predict([1, 2, 3], k=3)
        assert len(preds) > 0
        assert preds[0][0] == 4  # Next after [1,2,3] is 4


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="VHGT model requires CUDA + warp-lang for RT core layers"
)
class TestModelInitialization:
    """Test that models can be constructed (requires GPU)."""

    def test_small_model_params(self):
        from vhgt.config import CONFIGS
        from vhgt.model.transformer import VHGT

        config = CONFIGS["small"]
        model = VHGT(config)

        total = sum(p.numel() for p in model.parameters())
        assert total > 0

        wave_params = sum(
            p.numel() for n, p in model.named_parameters()
            if "wave_engine" in n
        )
        embed_params = sum(
            p.numel() for n, p in model.named_parameters()
            if "wte" in n or "lm_head" in n
        )
        assert wave_params > 0
        assert embed_params > 0
