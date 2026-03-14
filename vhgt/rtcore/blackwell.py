"""Blackwell hardware feature detection and optimization.

Detects and enables Blackwell-specific RT core features:
- Displaced Micro-Meshes (DMM): native heightfield representation
- Opacity Micro-Maps (OMM): hardware-accelerated weight sparsity
- Shader Execution Reordering (SER): cache-coherent ray batching

These features require OptiX 9.0+ and the proprietary NVIDIA driver.
When unavailable, software fallbacks are used transparently.
"""

import torch


def detect_blackwell_features() -> dict[str, bool]:
    """Detect available Blackwell hardware features.

    Returns:
        Dict of feature name -> available bool.
    """
    features = {
        "dmm": False,      # Displaced Micro-Meshes
        "omm": False,      # Opacity Micro-Maps
        "ser": False,      # Shader Execution Reordering
        "coop_vec": False,  # Cooperative Vectors
        "fp8_rt": False,   # FP8 in RT cores
    }

    if not torch.cuda.is_available():
        return features

    # Check compute capability (Blackwell = SM 100+)
    cc = torch.cuda.get_device_capability()
    cc_version = cc[0] * 10 + cc[1]

    if cc_version >= 100:
        # Blackwell GPU detected
        features["dmm"] = True
        features["omm"] = True
        features["ser"] = True
        features["fp8_rt"] = True

        # Cooperative Vectors requires OptiX 9.0
        try:
            import ctypes
            optix = ctypes.CDLL("libnvoptix.so.1")
            features["coop_vec"] = True
        except (OSError, ImportError):
            pass

    elif cc_version >= 89:
        # Ada Lovelace (RTX 4000/L40S) — partial support
        features["omm"] = True  # OMM available since Ada
        features["ser"] = True  # SER available since Ada

    return features


def get_device_info() -> dict:
    """Get GPU device information relevant to VHGT optimization.

    Returns:
        Dict with device name, compute capability, VRAM, RT core gen.
    """
    if not torch.cuda.is_available():
        return {"available": False}

    cc = torch.cuda.get_device_capability()
    name = torch.cuda.get_device_name()
    vram_gb = torch.cuda.get_device_properties(0).total_mem / (1024**3)

    # RT core generation by compute capability
    rt_gen_map = {
        75: 1,   # Turing (RTX 2000)
        80: 2,   # Ampere (RTX 3000, A100)
        86: 2,   # Ampere (RTX 3000 laptop)
        89: 3,   # Ada Lovelace (RTX 4000, L40S)
        90: 3,   # Hopper (H100)
        100: 4,  # Blackwell (RTX 5000, B200)
    }
    cc_key = cc[0] * 10 + cc[1]
    rt_gen = rt_gen_map.get(cc_key, 0)

    return {
        "available": True,
        "name": name,
        "compute_capability": f"{cc[0]}.{cc[1]}",
        "vram_gb": round(vram_gb, 1),
        "rt_core_gen": rt_gen,
        "features": detect_blackwell_features(),
    }


class SparseWeightMap:
    """Software Opacity Micro-Map emulation for weight sparsity.

    Tracks which regions of the weight matrix are near-zero and skips
    ray casting for those tiles. On Blackwell with OMM, this is done
    in hardware; on older GPUs, this provides a software approximation.

    The sparsity map is updated periodically (not every forward pass)
    based on the current wave field state.

    Args:
        out_features: Output dimension.
        in_features: Input dimension.
        tile_rows: Tile size (must match engine tile size).
        threshold: Magnitude threshold for "near-zero" weights.
        update_interval: Steps between sparsity map updates.
    """

    def __init__(
        self,
        out_features: int,
        in_features: int,
        tile_rows: int = 128,
        threshold: float = 0.001,
        update_interval: int = 100,
    ):
        self.out_features = out_features
        self.in_features = in_features
        self.tile_rows = tile_rows
        self.threshold = threshold
        self.update_interval = update_interval

        n_tiles = (out_features + tile_rows - 1) // tile_rows
        self._tile_active = torch.ones(n_tiles, dtype=torch.bool)
        self._step_count = 0
        self._sparsity_ratio = 0.0

    def should_update(self) -> bool:
        """Check if the sparsity map needs refreshing."""
        self._step_count += 1
        return self._step_count % self.update_interval == 0

    def update_from_tile(self, tile_idx: int, tile_weights: torch.Tensor):
        """Update sparsity status for a tile based on sampled weights.

        Args:
            tile_idx: Which tile (0-indexed).
            tile_weights: Weight tile tensor [tile_rows, in_features].
        """
        max_magnitude = tile_weights.abs().max().item()
        self._tile_active[tile_idx] = max_magnitude > self.threshold

    def is_tile_active(self, tile_idx: int) -> bool:
        """Check if a tile should be computed (not sparse)."""
        if tile_idx >= len(self._tile_active):
            return True
        return self._tile_active[tile_idx].item()

    @property
    def active_tiles(self) -> int:
        return self._tile_active.sum().item()

    @property
    def total_tiles(self) -> int:
        return len(self._tile_active)

    @property
    def sparsity(self) -> float:
        """Fraction of tiles that are skipped (0.0 = fully dense)."""
        return 1.0 - self.active_tiles / self.total_tiles

    def reset(self):
        """Reset all tiles to active."""
        self._tile_active.fill_(True)
        self._step_count = 0
