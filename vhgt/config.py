"""Model configurations for VHGT."""

from dataclasses import dataclass, field


@dataclass
class WaveConfig:
    """Configuration for RT Core wave engine."""

    num_waves: int = 400
    geometry: str = "dodecahedron"  # icosahedron (144), cube (72), dodecahedron (400)
    mesh_resolution: int = 128
    bvh_refit_interval: int = 4
    wave_scale_init: float = 0.02
    freq_init: str = "golden_ratio"  # golden_ratio, log_uniform, linear
    bilinear_sampling: bool = True
    tile_rows: int = 128  # Streaming tile size (rows per RT core batch)

    # Multi-LOD (Phase 2)
    draft_mesh_resolution: int = 32  # Low-res mesh for speculative draft
    use_multi_lod: bool = False  # Enable multi-LOD engine

    # Blackwell hardware features (Phase 2)
    # These are auto-detected and overridden at runtime if hardware supports them.
    use_dmm: bool = False   # Displaced Micro-Meshes (Blackwell 4th-gen RT)
    use_omm: bool = False   # Opacity Micro-Maps (Ada+ for sparsity)
    use_ser: bool = False   # Shader Execution Reordering (Ada+ for cache coherence)

    # Sparsity (Phase 2, software OMM fallback)
    sparsity_enabled: bool = False
    sparsity_threshold: float = 0.001  # Magnitude below which tiles are skipped
    sparsity_update_interval: int = 100  # Steps between sparsity map updates

    # Quantization (Phase 2)
    quantize_inference: str = "none"  # none, fp8, int8


@dataclass
class ConditioningConfig:
    """Configuration for gated conditioning."""

    enabled: bool = True
    gate_type: str = "multiplicative"
    zero_init: bool = True
    cfg_dropout: float = 0.15
    cfg_scale: float = 1.5
    num_phases: int = 5
    num_harmonics: int = 4


@dataclass
class SpectralConfig:
    """Configuration for spectral analysis."""

    enabled: bool = True
    risk_engine: bool = True
    k_scales: tuple = (3, 8, 14)
    use_mobius: bool = True
    anomaly_threshold: float = 3.0
    amplitude_alpha: float = 2.0
    attenuator_alphas: tuple = (1.0, 3.0, 5.0)


@dataclass
class SpeculativeConfig:
    """Configuration for multi-LOD speculative decoding (Phase 2)."""

    enabled: bool = False
    n_speculative: int = 4  # Draft tokens before verification
    acceptance_threshold: float = 0.8  # p_verify >= threshold * p_draft


@dataclass
class MoEConfig:
    """Configuration for Mixture of Experts layers.

    Each expert is an RTCoreSwiGLU instance with its own wave engine.
    Expert weights are generated procedurally -- never stored in memory.
    This enables scaling to 1T-100T parameter equivalents.
    """

    enabled: bool = False
    n_experts: int = 8           # Total routable experts per layer
    n_experts_active: int = 2    # Experts selected per token (top-k)
    shared_expert: bool = True   # Always-active shared expert for stability
    aux_loss_weight: float = 0.01  # Auxiliary load balancing loss weight


@dataclass
class ModelConfig:
    """Full model configuration."""

    # Architecture
    n_layer: int = 12
    n_head: int = 12
    n_embd: int = 768
    vocab_size: int = 50304  # GPT-2 vocab padded to multiple of 64
    block_size: int = 1024
    dropout: float = 0.0
    bias: bool = False

    # Attention
    use_flash_attn: bool = True
    use_kv_cache: bool = True
    use_rope: bool = True

    # MLP
    mlp_type: str = "swiglu"
    mlp_ratio: float = 8 / 3  # SwiGLU intermediate ratio

    # Wave engine
    wave: WaveConfig = field(default_factory=WaveConfig)

    # Conditioning
    conditioning: ConditioningConfig = field(default_factory=ConditioningConfig)

    # Spectral analysis
    spectral: SpectralConfig = field(default_factory=SpectralConfig)

    # Speculative decoding (Phase 2)
    speculative: SpeculativeConfig = field(default_factory=SpeculativeConfig)

    # Mixture of Experts
    moe: MoEConfig = field(default_factory=MoEConfig)

    # Inference
    ngram_cache_size: int = 16384


# Preset configurations matching GPT-2 family
CONFIGS = {
    "small": ModelConfig(n_layer=12, n_head=12, n_embd=768),
    "medium": ModelConfig(n_layer=24, n_head=16, n_embd=1024),
    "large": ModelConfig(n_layer=36, n_head=20, n_embd=1280),
    "xl": ModelConfig(n_layer=48, n_head=25, n_embd=1600),
}
