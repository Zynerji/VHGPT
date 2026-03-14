"""N-gram pattern cache for speculative token prediction."""

import torch
from collections import defaultdict


class NgramPatternCache:
    """N-gram pattern cache for fast speculative decoding.

    Tracks observed token N-grams and predicts likely continuations,
    enabling speculative decoding without a separate draft model.

    Args:
        max_size: Maximum number of N-gram patterns to cache.
        n_range: Range of N-gram sizes to track (min_n, max_n).
        min_count: Minimum observation count before using a pattern.
    """

    def __init__(
        self,
        max_size: int = 16384,
        n_range: tuple[int, int] = (2, 6),
        min_count: int = 2,
    ):
        self.max_size = max_size
        self.min_n, self.max_n = n_range
        self.min_count = min_count

        # pattern (tuple of token ids) -> {next_token: count}
        self._patterns: dict[tuple[int, ...], dict[int, int]] = defaultdict(
            lambda: defaultdict(int)
        )
        self._total_patterns = 0

    def observe(self, token_ids: list[int] | torch.Tensor):
        """Record token sequence and update N-gram statistics.

        Args:
            token_ids: Sequence of token IDs.
        """
        if isinstance(token_ids, torch.Tensor):
            token_ids = token_ids.tolist()

        for n in range(self.min_n, self.max_n + 1):
            for i in range(len(token_ids) - n):
                pattern = tuple(token_ids[i : i + n])
                next_token = token_ids[i + n]
                self._patterns[pattern][next_token] += 1
                self._total_patterns += 1

        # Eviction: remove least frequent patterns if over capacity
        if len(self._patterns) > self.max_size:
            self._evict()

    def predict(
        self,
        context: list[int] | torch.Tensor,
        k: int = 5,
    ) -> list[tuple[int, float]]:
        """Predict next tokens based on N-gram patterns.

        Searches from longest to shortest N-gram for best match.

        Args:
            context: Recent token context.
            k: Number of top predictions to return.

        Returns:
            List of (token_id, probability) tuples, sorted by probability.
        """
        if isinstance(context, torch.Tensor):
            context = context.tolist()

        # Try longest N-gram first (most specific)
        for n in range(self.max_n, self.min_n - 1, -1):
            if len(context) < n:
                continue

            pattern = tuple(context[-n:])
            if pattern in self._patterns:
                counts = self._patterns[pattern]
                total = sum(counts.values())

                if total < self.min_count:
                    continue

                # Sort by count, return top-k with probabilities
                sorted_tokens = sorted(counts.items(), key=lambda x: -x[1])[:k]
                return [(tok, count / total) for tok, count in sorted_tokens]

        return []

    def speculate(
        self,
        context: list[int] | torch.Tensor,
        n_tokens: int = 3,
    ) -> list[int]:
        """Speculatively predict multiple future tokens.

        Args:
            context: Recent token context.
            n_tokens: Number of tokens to speculate.

        Returns:
            List of speculated token IDs.
        """
        if isinstance(context, torch.Tensor):
            context = context.tolist()

        speculated = []
        current_context = list(context)

        for _ in range(n_tokens):
            predictions = self.predict(current_context, k=1)
            if not predictions:
                break

            token_id, prob = predictions[0]
            if prob < 0.3:  # Confidence threshold
                break

            speculated.append(token_id)
            current_context.append(token_id)

        return speculated

    def _evict(self):
        """Evict least frequent patterns to stay under max_size."""
        # Score each pattern by total count
        scored = [
            (pattern, sum(counts.values()))
            for pattern, counts in self._patterns.items()
        ]
        scored.sort(key=lambda x: x[1])

        # Remove bottom 25%
        n_remove = len(scored) // 4
        for pattern, _ in scored[:n_remove]:
            del self._patterns[pattern]

    @property
    def size(self) -> int:
        return len(self._patterns)

    def reset(self):
        """Clear all cached patterns."""
        self._patterns.clear()
        self._total_patterns = 0
