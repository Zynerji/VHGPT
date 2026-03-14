"""Multi-scale coherence metrics for wave field monitoring."""

import numpy as np
from collections import deque


class CoherenceTracker:
    """Multi-scale coherence tracking for wave field health.

    Monitors wave parameter coherence across multiple time scales
    and detects phase-locking, energy equipartition, and amplitude
    collapse events.

    Args:
        scales: Time scales for coherence measurement.
        window_size: Rolling window size.
        collapse_threshold: Amplitude CV threshold for collapse detection.
    """

    def __init__(
        self,
        scales: tuple[int, ...] = (5, 20, 50),
        window_size: int = 200,
        collapse_threshold: float = 0.01,
    ):
        self.scales = scales
        self.window_size = window_size
        self.collapse_threshold = collapse_threshold

        self._freq_history = deque(maxlen=window_size)
        self._amp_history = deque(maxlen=window_size)
        self._phase_history = deque(maxlen=window_size)

    def observe(
        self,
        frequencies: np.ndarray,
        amplitudes: np.ndarray,
        phases: np.ndarray,
    ) -> dict:
        """Record wave parameter snapshot and compute coherence metrics.

        Args:
            frequencies: Current frequencies [n_waves].
            amplitudes: Current amplitudes [n_waves].
            phases: Current phases [n_waves].

        Returns:
            Dictionary with coherence metrics.
        """
        self._freq_history.append(frequencies.copy())
        self._amp_history.append(amplitudes.copy())
        self._phase_history.append(phases.copy())

        metrics = {}

        # Amplitude health
        amp_cv = amplitudes.std() / (amplitudes.mean() + 1e-8)
        metrics["amp_cv"] = float(amp_cv)
        metrics["amp_collapse"] = bool(amp_cv < self.collapse_threshold)
        metrics["amp_mean"] = float(amplitudes.mean())
        metrics["amp_std"] = float(amplitudes.std())

        # Phase coherence (distance from constructive interference)
        phases_mod = phases % (2 * np.pi)
        phase_mean = float(np.mean(phases_mod))
        metrics["phase_mean"] = phase_mean
        metrics["phase_std"] = float(np.std(phases_mod))

        # Frequency diversity
        metrics["freq_entropy"] = float(self._entropy(frequencies))

        # Multi-scale coherence
        if len(self._amp_history) >= max(self.scales):
            for scale in self.scales:
                recent = np.array(list(self._amp_history)[-scale:])
                # Temporal coherence: how stable are amplitudes over this window
                temporal_cv = recent.std(axis=0).mean() / (recent.mean() + 1e-8)
                metrics[f"temporal_coherence_{scale}"] = float(1.0 - min(temporal_cv, 1.0))

        # Energy equipartition (if we have enough data)
        if len(self._amp_history) > 1:
            metrics["energy_balance"] = float(self._energy_balance(amplitudes))

        return metrics

    def _entropy(self, values: np.ndarray) -> float:
        """Compute normalized entropy of a distribution."""
        hist, _ = np.histogram(values, bins=20, density=True)
        hist = hist + 1e-8
        hist = hist / hist.sum()
        entropy = -np.sum(hist * np.log(hist))
        max_entropy = np.log(len(hist))
        return entropy / (max_entropy + 1e-8)

    def _energy_balance(self, amplitudes: np.ndarray) -> float:
        """Compute energy balance ratio (1.0 = perfect equipartition).

        Splits amplitudes into two halves and checks energy distribution.
        """
        n = len(amplitudes)
        if n < 2:
            return 1.0

        half = n // 2
        energy_a = np.sum(amplitudes[:half] ** 2)
        energy_b = np.sum(amplitudes[half:] ** 2)
        total = energy_a + energy_b + 1e-8

        # Perfect balance = 0.5/0.5, return ratio of smaller to larger
        ratio_a = energy_a / total
        ratio_b = energy_b / total
        return float(min(ratio_a, ratio_b) / (max(ratio_a, ratio_b) + 1e-8))

    def get_summary(self) -> dict:
        """Get summary statistics over the full observation window."""
        if len(self._amp_history) < 2:
            return {}

        amps = np.array(self._amp_history)
        phases = np.array(self._phase_history)

        return {
            "window_size": len(self._amp_history),
            "mean_amp_cv": float(amps.std(axis=1).mean() / (amps.mean() + 1e-8)),
            "phase_drift": float(np.std(phases.mean(axis=1))),
            "collapse_events": int(
                sum(1 for a in amps if a.std() / (a.mean() + 1e-8) < self.collapse_threshold)
            ),
        }

    def reset(self):
        """Reset all state."""
        self._freq_history.clear()
        self._amp_history.clear()
        self._phase_history.clear()
