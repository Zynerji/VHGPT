"""Online eigenbasis spectral analysis for wave field health monitoring."""

import numpy as np
from collections import deque


class SpectralRiskEngine:
    """Online spectral risk engine for monitoring wave field health.

    Performs multi-scale eigendecomposition on wave parameter trajectories
    to detect anomalies, track coherence, and provide spectral attenuation
    signals.

    Args:
        k_scales: Tuple of eigenvalue counts for multi-scale analysis.
        window_size: Number of observations to maintain in rolling window.
        anomaly_threshold: Standard deviations for anomaly detection.
        use_mobius: Whether to apply Mobius closure for topological consistency.
        amplitude_alpha: Attenuation alpha for spectral distance weighting.
    """

    def __init__(
        self,
        k_scales: tuple[int, ...] = (3, 8, 14),
        window_size: int = 100,
        anomaly_threshold: float = 3.0,
        use_mobius: bool = True,
        amplitude_alpha: float = 2.0,
    ):
        self.k_scales = k_scales
        self.window_size = window_size
        self.anomaly_threshold = anomaly_threshold
        self.use_mobius = use_mobius
        self.amplitude_alpha = amplitude_alpha

        # Rolling observation window
        self._observations = deque(maxlen=window_size)
        self._eigenvalues = {k: None for k in k_scales}
        self._eigenvectors = {k: None for k in k_scales}
        self._mean = None
        self._std = None
        self._spectral_distances = deque(maxlen=window_size)

    def observe(self, wave_params: np.ndarray) -> dict:
        """Record a wave parameter snapshot and update eigenbasis.

        Args:
            wave_params: Flattened wave parameters (1D array).

        Returns:
            Dictionary with spectral metrics.
        """
        self._observations.append(wave_params.copy())

        if len(self._observations) < max(self.k_scales) + 2:
            return {"ready": False}

        # Update running statistics
        obs_matrix = np.array(self._observations)
        self._mean = obs_matrix.mean(axis=0)
        self._std = obs_matrix.std(axis=0) + 1e-8

        # Centered, normalized observations
        centered = (obs_matrix - self._mean) / self._std

        # Covariance matrix
        cov = centered.T @ centered / (len(centered) - 1)

        # Multi-scale eigendecomposition
        metrics = {"ready": True}
        for k in self.k_scales:
            k_actual = min(k, cov.shape[0] - 1)
            if k_actual < 1:
                continue

            try:
                eigenvalues, eigenvectors = np.linalg.eigh(cov)
                # Take top-k eigenvalues (largest)
                idx = np.argsort(eigenvalues)[::-1][:k_actual]
                self._eigenvalues[k] = eigenvalues[idx]
                self._eigenvectors[k] = eigenvectors[:, idx]

                # Explained variance ratio
                total_var = eigenvalues.sum()
                explained = self._eigenvalues[k].sum() / (total_var + 1e-8)
                metrics[f"explained_var_k{k}"] = float(explained)

                # Spectral entropy (eigenvalue distribution uniformity)
                ev_norm = np.abs(self._eigenvalues[k]) + 1e-8
                ev_prob = ev_norm / ev_norm.sum()
                entropy = -np.sum(ev_prob * np.log(ev_prob + 1e-8))
                metrics[f"spectral_entropy_k{k}"] = float(entropy)
            except np.linalg.LinAlgError:
                continue

        # Spectral distance from current to running eigenbasis
        current = (wave_params - self._mean) / self._std
        spectral_dist = self._compute_spectral_distance(current)
        self._spectral_distances.append(spectral_dist)
        metrics["spectral_distance"] = float(spectral_dist)

        # Anomaly detection
        if len(self._spectral_distances) > 10:
            dist_array = np.array(self._spectral_distances)
            dist_mean = dist_array.mean()
            dist_std = dist_array.std() + 1e-8
            z_score = (spectral_dist - dist_mean) / dist_std
            metrics["anomaly_z"] = float(z_score)
            metrics["is_anomaly"] = bool(abs(z_score) > self.anomaly_threshold)

        # Mobius closure
        if self.use_mobius:
            metrics["mobius_closure"] = float(self._mobius_closure(current))

        return metrics

    def _compute_spectral_distance(self, x: np.ndarray) -> float:
        """Compute spectral distance of observation from eigenbasis."""
        k = self.k_scales[0]
        if self._eigenvectors.get(k) is None:
            return 0.0

        V = self._eigenvectors[k]
        projection = V @ (V.T @ x)
        residual = x - projection
        return float(np.linalg.norm(residual))

    def _mobius_closure(self, x: np.ndarray) -> float:
        """Compute Mobius topological closure metric.

        Measures whether the trajectory forms a closed loop in
        spectral space, indicating stable oscillatory behavior.
        """
        if len(self._observations) < 20:
            return 0.0

        obs = np.array(self._observations)
        centered = (obs - self._mean) / self._std

        # Project onto top-2 eigenvectors
        k = self.k_scales[0]
        if self._eigenvectors.get(k) is None or self._eigenvectors[k].shape[1] < 2:
            return 0.0

        V2 = self._eigenvectors[k][:, :2]
        projected = centered @ V2  # [window, 2]

        # Closure: distance between start and end of trajectory
        start = projected[:5].mean(axis=0)
        end = projected[-5:].mean(axis=0)
        closure = np.linalg.norm(start - end)

        # Normalize by trajectory length
        diffs = np.diff(projected, axis=0)
        traj_length = np.sum(np.linalg.norm(diffs, axis=1)) + 1e-8

        return float(closure / traj_length)

    def get_attenuation(self, wave_params: np.ndarray) -> np.ndarray:
        """Compute spectral attenuation weights for wave parameters.

        Uses graph Laplacian to attenuate parameters that are spectrally
        distant from the stable eigenbasis.

        Args:
            wave_params: Wave parameters to attenuate.

        Returns:
            Attenuation weights (same shape as wave_params).
        """
        if self._mean is None or self._eigenvectors.get(self.k_scales[0]) is None:
            return np.ones_like(wave_params)

        x = (wave_params - self._mean) / self._std
        V = self._eigenvectors[self.k_scales[0]]

        # Project and reconstruct
        proj = V @ (V.T @ x)
        residual = np.abs(x - proj)

        # Attenuation: exp(-alpha * residual^2)
        attenuation = np.exp(-self.amplitude_alpha * residual ** 2)

        return attenuation

    def reset(self):
        """Reset all state."""
        self._observations.clear()
        self._eigenvalues = {k: None for k in self.k_scales}
        self._eigenvectors = {k: None for k in self.k_scales}
        self._mean = None
        self._std = None
        self._spectral_distances.clear()
