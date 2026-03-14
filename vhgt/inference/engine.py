"""VHGPT inference engine with wave KV cache and N-gram pattern matching."""

import argparse
import sys

import torch
import torch.nn.functional as F

from vhgt.config import CONFIGS, ModelConfig
from vhgt.model.transformer import VHGT
from vhgt.inference.ngram_cache import NgramPatternCache
from vhgt.inference.wave_kv import WaveKVManager


class VHGTInferenceEngine:
    """High-performance inference engine for VHGPT models.

    Features:
    - Wave KV cache: O(1) memory regardless of sequence length (default)
    - Standard KV cache: exact, O(seq x dim) memory (fallback)
    - N-gram pattern cache for speculative hints
    - Temperature and top-k/top-p sampling

    Args:
        model: VHGT model instance.
        kv_mode: KV cache mode — "wave" (default), "standard", or "none".
        wave_n_waves: Wave components for wave KV cache (more = better quality).
        wave_window_size: Exact sliding window for recent tokens.
        ngram_cache_size: Size of the N-gram pattern cache.
        device: Device for inference.
    """

    def __init__(
        self,
        model: VHGT,
        kv_mode: str = "wave",
        wave_n_waves: int = 128,
        wave_window_size: int = 64,
        ngram_cache_size: int = 16384,
        device: torch.device = torch.device("cuda"),
    ):
        self.model = model.to(device).eval()
        self.device = device
        self.kv_mode = kv_mode
        self.ngram_cache = NgramPatternCache(max_size=ngram_cache_size)

        # Create wave KV manager if wave mode
        self.wave_kv = None
        if kv_mode == "wave":
            self.wave_kv = WaveKVManager.for_model(
                model,
                n_waves=wave_n_waves,
                window_size=wave_window_size,
                device=device,
            )

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str,
        config: ModelConfig | str = "small",
        kv_mode: str = "wave",
        device: torch.device = torch.device("cuda"),
    ) -> "VHGTInferenceEngine":
        """Load model from checkpoint.

        Args:
            checkpoint_path: Path to model checkpoint.
            config: ModelConfig or preset name.
            kv_mode: KV cache mode — "wave", "standard", or "none".
            device: Device for inference.

        Returns:
            Initialized inference engine.
        """
        if isinstance(config, str):
            config = CONFIGS[config]

        model = VHGT(config)

        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        state_dict = ckpt.get("model_state_dict", ckpt)
        model.load_state_dict(state_dict, strict=False)

        return cls(
            model=model,
            kv_mode=kv_mode,
            ngram_cache_size=config.ngram_cache_size,
            device=device,
        )

    @torch.no_grad()
    def generate(
        self,
        prompt_tokens: list[int] | torch.Tensor,
        max_new_tokens: int = 100,
        temperature: float = 0.8,
        top_k: int | None = 50,
        top_p: float | None = None,
    ) -> list[int]:
        """Generate tokens from a prompt.

        Args:
            prompt_tokens: Input token IDs.
            max_new_tokens: Maximum tokens to generate.
            temperature: Sampling temperature.
            top_k: Top-k filtering.
            top_p: Nucleus sampling threshold.

        Returns:
            List of generated token IDs (prompt + generated).
        """
        if isinstance(prompt_tokens, list):
            prompt_tokens = torch.tensor([prompt_tokens], dtype=torch.long, device=self.device)
        elif prompt_tokens.dim() == 1:
            prompt_tokens = prompt_tokens.unsqueeze(0).to(self.device)

        generated = self.model.generate(
            prompt_tokens,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            use_kv_cache=(self.kv_mode == "standard"),
            wave_kv_manager=self.wave_kv,
        )

        output_tokens = generated[0].tolist()

        # Update N-gram cache with generated sequence
        self.ngram_cache.observe(output_tokens)

        return output_tokens

    @torch.no_grad()
    def logits(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Get logits for a token sequence (no generation).

        Args:
            token_ids: Input tokens [batch, seq].

        Returns:
            Logits [batch, seq, vocab_size].
        """
        logits, _, _ = self.model(token_ids.to(self.device))
        return logits

    def get_ngram_predictions(
        self,
        context: list[int],
        k: int = 5,
    ) -> list[tuple[int, float]]:
        """Get N-gram based predictions for next token.

        Args:
            context: Recent token context.
            k: Number of predictions.

        Returns:
            List of (token_id, probability) predictions.
        """
        return self.ngram_cache.predict(context, k=k)

    def cache_stats(self) -> dict | None:
        """Get wave KV cache memory statistics, or None if using standard cache."""
        if self.wave_kv is not None:
            return self.wave_kv.stats()
        return None


def main():
    """CLI entry point for inference."""
    parser = argparse.ArgumentParser(description="VHGPT Inference")
    parser.add_argument("--model", required=True, help="Path to model checkpoint")
    parser.add_argument("--config", default="small", help="Model config preset")
    parser.add_argument("--prompt", required=True, help="Text prompt")
    parser.add_argument("--max-tokens", type=int, default=100)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument(
        "--kv-cache", default="wave", choices=["wave", "standard", "none"],
        help="KV cache mode: wave (compressed, default), standard (exact), none",
    )
    parser.add_argument("--wave-n-waves", type=int, default=128,
                        help="Wave components for wave KV cache")
    parser.add_argument("--wave-window", type=int, default=64,
                        help="Exact sliding window size for recent tokens")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    try:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained("gpt2")
    except ImportError:
        print("Install transformers: pip install transformers")
        sys.exit(1)

    device = torch.device(args.device)
    engine = VHGTInferenceEngine.from_checkpoint(
        args.model,
        config=args.config,
        kv_mode=args.kv_cache,
        device=device,
    )

    tokens = tokenizer.encode(args.prompt)
    output_tokens = engine.generate(
        tokens,
        max_new_tokens=args.max_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
    )

    print(tokenizer.decode(output_tokens))

    # Print cache stats if wave mode
    stats = engine.cache_stats()
    if stats:
        print(f"\n--- Wave KV Cache ---")
        print(f"Cached tokens:    {stats['cached_tokens']}")
        print(f"Wave cache:       {stats['wave_cache_mb']} MB")
        print(f"Standard would be: {stats['standard_cache_mb']} MB")
        print(f"Compression:      {stats['compression_ratio']}x")


if __name__ == "__main__":
    main()
