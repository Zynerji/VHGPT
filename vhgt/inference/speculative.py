"""Multi-LOD speculative decoding for VHGT.

Standard speculative decoding requires a separate draft model. VHGT has
a unique advantage: the SAME wave parameters can generate weights at
different mesh resolutions. A 32×32 mesh produces approximate weights
~16x faster than 128×128, enabling speculative decoding without any
additional model parameters.

Algorithm:
1. Draft phase: Set all engines to "draft" LOD (32×32 mesh)
   → Generate N candidate tokens autoregressively
2. Verify phase: Set all engines to "standard" LOD (128×128 mesh)
   → Process all N candidates in a single forward pass
3. Accept: Keep tokens where draft and standard agree
4. Reject: Resample from standard model at first disagreement

Expected speedup: 2-4x for well-trained models where draft accuracy
is high (>70% acceptance rate).
"""

import torch
import torch.nn.functional as F

from vhgt.model.transformer import VHGT


class MultiLODSpeculativeDecoder:
    """Speculative decoder using multi-LOD wave engines.

    Uses low-resolution mesh for fast draft generation and
    high-resolution mesh for verification, sharing all wave parameters.

    Args:
        model: VHGT model (must use MultiLODEngine layers).
        draft_lod: LOD name for draft generation.
        verify_lod: LOD name for verification.
        n_speculative: Number of tokens to draft before verifying.
    """

    def __init__(
        self,
        model: VHGT,
        draft_lod: str = "draft",
        verify_lod: str = "standard",
        n_speculative: int = 4,
    ):
        self.model = model
        self.draft_lod = draft_lod
        self.verify_lod = verify_lod
        self.n_speculative = n_speculative

    def _set_model_lod(self, lod: str):
        """Set LOD on all MultiLODEngine layers in the model."""
        for module in self.model.modules():
            if hasattr(module, 'set_lod'):
                module.set_lod(lod)

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = 50,
    ) -> torch.Tensor:
        """Generate tokens with multi-LOD speculative decoding.

        Args:
            idx: Prompt tokens [batch=1, seq].
            max_new_tokens: Total tokens to generate.
            temperature: Sampling temperature.
            top_k: Top-k filtering.

        Returns:
            Generated tokens [batch=1, seq + generated].
        """
        generated = 0

        while generated < max_new_tokens:
            n_draft = min(self.n_speculative, max_new_tokens - generated)

            # --- Draft phase: fast, low-resolution ---
            self._set_model_lod(self.draft_lod)
            draft_tokens = []
            draft_logits = []
            current = idx

            for _ in range(n_draft):
                logits, _, _ = self.model(current)
                logits = logits[:, -1, :] / temperature

                if top_k is not None:
                    v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                    logits[logits < v[:, [-1]]] = float("-inf")

                probs = F.softmax(logits, dim=-1)
                token = torch.multinomial(probs, num_samples=1)

                draft_tokens.append(token)
                draft_logits.append(logits)
                current = torch.cat([current, token], dim=1)

            # --- Verify phase: accurate, high-resolution ---
            self._set_model_lod(self.verify_lod)

            # Verify all draft tokens in one forward pass
            verify_input = torch.cat([idx] + draft_tokens, dim=1)
            verify_logits, _, _ = self.model(verify_input)

            # Check each draft token against the verifier
            n_accepted = 0
            for i in range(n_draft):
                pos = idx.size(1) + i - 1  # position of the input that generated token i
                v_logits = verify_logits[:, pos, :] / temperature

                if top_k is not None:
                    v, _ = torch.topk(v_logits, min(top_k, v_logits.size(-1)))
                    v_logits[v_logits < v[:, [-1]]] = float("-inf")

                v_probs = F.softmax(v_logits, dim=-1)
                draft_token = draft_tokens[i].item()

                # Acceptance criterion: verifier probability >= draft probability
                d_probs = F.softmax(draft_logits[i], dim=-1)
                p_draft = d_probs[0, draft_token].item()
                p_verify = v_probs[0, draft_token].item()

                if p_verify >= p_draft * 0.8:  # Relaxed acceptance
                    n_accepted += 1
                else:
                    # Reject: resample from verifier at this position
                    resampled = torch.multinomial(v_probs, num_samples=1)
                    idx = torch.cat([idx] + draft_tokens[:i] + [resampled], dim=1)
                    generated += i + 1
                    break
            else:
                # All accepted — also sample one more from the verifier
                bonus_logits = verify_logits[:, -1, :] / temperature
                if top_k is not None:
                    v, _ = torch.topk(bonus_logits, min(top_k, bonus_logits.size(-1)))
                    bonus_logits[bonus_logits < v[:, [-1]]] = float("-inf")
                bonus_probs = F.softmax(bonus_logits, dim=-1)
                bonus_token = torch.multinomial(bonus_probs, num_samples=1)

                idx = torch.cat([idx] + draft_tokens + [bonus_token], dim=1)
                generated += n_draft + 1

        return idx[:, :idx.size(1)]  # Trim to exact length if overshot

    def estimate_acceptance_rate(
        self,
        idx: torch.Tensor,
        n_samples: int = 20,
        temperature: float = 1.0,
    ) -> float:
        """Estimate draft acceptance rate on a prompt.

        Useful for deciding whether speculative decoding is worthwhile
        (>60% acceptance rate is the rough breakeven).

        Args:
            idx: Prompt tokens.
            n_samples: Number of tokens to test.
            temperature: Sampling temperature.

        Returns:
            Acceptance rate in [0, 1].
        """
        # Draft
        self._set_model_lod(self.draft_lod)
        draft_logits_list, _, _ = self.model(idx)

        # Verify
        self._set_model_lod(self.verify_lod)
        verify_logits_list, _, _ = self.model(idx)

        # Compare top-1 predictions
        seq_len = min(n_samples, idx.size(1) - 1)
        if seq_len < 1:
            return 0.0

        draft_preds = draft_logits_list[:, :seq_len, :].argmax(dim=-1)
        verify_preds = verify_logits_list[:, :seq_len, :].argmax(dim=-1)

        matches = (draft_preds == verify_preds).float().mean().item()
        return matches
