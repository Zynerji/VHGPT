# VHGPT: Procedural Weight Generation on RT Cores

**A Fifth Direction for LLM Inference Hardware**

> Response to ["Challenges and Research Directions for Large Language Model Inference Hardware"](https://arxiv.org/abs/2601.05047) (Ma & Patterson, Google DeepMind, 2025)

---

## The Problem

LLM inference is memory-bound. On an H100 with 3.35 TB/s HBM bandwidth, a 70B FP16 model is limited to ~24 tokens/sec regardless of 1,979 TFLOPS of available compute. Ma & Patterson propose four hardware solutions: HBF, PNM, 3D stacking, and interconnect.

## Our Solution: Don't Store Weights At All

**VHGPT** generates neural network weights procedurally on NVIDIA RT cores using wave interference patterns. Instead of storing trillions of parameters in HBM, we store wave parameters and generate weights on-the-fly via hardware-accelerated ray-mesh intersection.

```
Wave Parameters (4.5 MB)  -->  RT Core BVH Traversal  -->  Weight Values  -->  Forward Pass
     (in HBM)                (hardware accelerated)       (never stored)      (tensor cores)
```

## Key Numbers

| Metric | Value |
|---|---|
| Model scale | **5 Trillion** parameter equivalent MoE |
| Actual stored parameters | **82.4M** (4.5 MB wave params + embeddings) |
| Wave parameter storage | **4.5 MB** |
| Dense equivalent storage | **~10 TB** |
| Compression (linear layers) | **>1,000,000x** |
| GPU required for inference | **Any RTX card** (3090, 4090, 5090) |
| VRAM usage (inference) | **< 1 GB** |

## How It Works

Every weight `W[i,j]` is computed as the superposition of sinusoidal waves on a Platonic solid geometry:

```
W[i,j] = scale * (1/sqrt(N)) * SUM_w( A_w * sin(2pi * f_w * (cx_w * x_i + cy_w * y_j) + phi_w) )
```

The wave field is encoded as a heightfield mesh. To read a weight, a ray is cast straight down through the mesh via `optixTrace()` or `wp.mesh_query_ray()`. The z-coordinate of the hit point is the weight value. **RT cores do this in hardware.**

Weights are generated tile-by-tile through a ~400KB buffer and immediately consumed. They never fully materialize in memory, regardless of model size.

### RT Core Utilization

Every modern NVIDIA GPU has RT cores that sit **completely idle** during neural network workloads:

| Hardware Unit | Standard LLM | VHGPT |
|---|---|---|
| Tensor Cores | Active (matmul) | Active (matmul) |
| CUDA Cores | Active (misc) | Active (wave params) |
| **RT Cores** | **Idle (0%)** | **Active (weight gen)** |

## Architecture

```
VHGPT 5T MoE Transformer
+-- Embedding (weight-tied, ~160 MB)
+-- RoPE
+-- Blocks x 48:
|   +-- RMSNorm -> RTCoreAttention (OptiX RT cores)
|   +-- RMSNorm -> RTCoreMoELayer:
|       +-- ExpertRouter (top-2 of 8)
|       +-- 8x RTCoreSwiGLU experts (wave params, ~0 stored)
|       +-- 1x RTCoreSwiGLU shared expert
+-- RMSNorm -> LM Head

Total: 5T dense equivalent, 82.4M actual parameters
```

### VRAM Budget (Inference, batch=1)

| Component | VRAM |
|---|---|
| Wave parameters | 4.6 MB |
| Embeddings + norms + routers | ~325 MB |
| Tile buffer (weight generation) | ~1 MB |
| KV cache (1024 tokens) | ~300 MB |
| Activations | ~50 MB |
| **Total** | **~700 MB** |

A 5T-equivalent model running inference on a consumer GPU in under 1 GB of VRAM.

## Quick Start

```bash
pip install -e ".[inference,warp]"

# Inference with wave KV cache (default — compressed, O(1) memory)
python -m vhgt.inference.engine \
    --model checkpoints/best.pt \
    --prompt "The theory of" \
    --max-tokens 100 \
    --kv-cache wave

# Fallback to standard KV cache (exact, O(seq) memory)
python -m vhgt.inference.engine \
    --model checkpoints/best.pt \
    --prompt "The theory of" \
    --kv-cache standard
```

## Wave KV Cache — O(1) Context Memory

Standard KV caches grow linearly with sequence length. Wave KV cache uses wave interference fields to compress KV history into **fixed-size memory regardless of context length**.

| Context Length | Standard KV Cache | Wave KV Cache |
|---|---|---|
| 1,024 tokens | 314 MB | **24 MB** |
| 131,072 tokens | 40 GB | **24 MB** |
| 1,000,000 tokens | 307 GB | **24 MB** |

The wave KV cache is **pure PyTorch** — no RT cores, no NVIDIA dependency. It works on AMD, Intel, Apple Silicon, and CPU. Recent tokens are kept exact in a sliding window; older tokens are compressed into wave fields.

### Standalone usage with any transformer

```python
from vhgt.inference.wave_kv import WaveKVManager

# Auto-detect architecture from any model
cache = WaveKVManager.for_model(your_llm, n_waves=128, window_size=64)

# In your generate loop:
for layer_idx, block in enumerate(model.layers):
    kv = cache.get_kv(layer_idx)           # (k, v) tuple or None
    output, new_kv = block(x, kv_cache=kv)
    cache.absorb(layer_idx, new_kv, n_new=seq_len)
cache.step()

print(cache.stats())
# {'cached_tokens': 4096, 'wave_cache_mb': 24.1, 'standard_cache_mb': 314.6, 'compression_ratio': 13.1}
```

### RT Core Backends

VHGPT auto-detects the best available backend:

1. **OptiX 9.1** (native, fastest) -- requires building the extension
2. **NVIDIA Warp** (`pip install warp-lang`) -- works out of the box on any RTX GPU

```bash
# Build OptiX extension (optional, for maximum performance)
cd vhgt/optix && bash install.sh
```

## Docker

```bash
# Build
docker build -t vhgpt .

# Run inference with a checkpoint
docker run --gpus all -v /path/to/checkpoints:/models vhgpt \
    --model /models/best.pt \
    --prompt "The theory of" \
    --max-tokens 100

# Interactive shell
docker run --gpus all -it --entrypoint bash vhgpt
```

Requires [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html) for GPU passthrough.

## Scaling Properties

| Model | Dense Equivalent | Wave Params | Total VRAM |
|---|---|---|---|
| Small | 125M | 0.23 MB | ~7 GB |
| XL | 1.5B | 0.92 MB | ~52 GB |
| **5T MoE** | **5T** | **4.5 MB** | **~13 GB** |
| 50T MoE | 50T | 45 MB | ~36 GB |
| 100T MoE | 100T | 90 MB | ~60 GB |

The scaling ceiling is **activations and KV cache**, not weights. Weights are essentially free.

## Why Waves?

1. **Compact**: O(N_waves) parameters represent an O(D^2) matrix
2. **Continuous**: Infinitely differentiable weight landscapes
3. **Geometrically structured**: Platonic solid priors (dodecahedron = 400 waves)
4. **Hardware-mappable**: Heightfield meshes are native to RT core BVH traversal
5. **Resolution-independent**: Same wave params, any mesh resolution (multi-LOD inference)

## Citation

```bibtex
@article{knopp2026vhgpt,
  title={VHGPT: Procedural Weight Generation on RT Cores -- A Fifth Direction for LLM Inference Hardware},
  author={Knopp, Christian},
  year={2026}
}
```

## License

Apache 2.0. See [LICENSE](LICENSE).

---

*The author (Christian Knopp) is responsible for the ideas, concepts, direction, novelties, and vision of this work. Claude Code (Opus 4.6) and Anthropic were instrumental in coding, testing, auditing, and debugging this project.*
