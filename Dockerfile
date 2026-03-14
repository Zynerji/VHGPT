# VHGPT: Procedural Weight Generation on RT Cores
# Inference container for RTX GPUs (3090, 4090, 5090, etc.)
#
# Build:
#   docker build -t vhgpt .
#
# Run inference:
#   docker run --gpus all vhgpt \
#     --model /models/best.pt \
#     --prompt "The theory of" \
#     --max-tokens 100
#
# Run with local checkpoint:
#   docker run --gpus all -v /path/to/checkpoints:/models vhgpt \
#     --model /models/best.pt \
#     --prompt "The theory of"
#
# Interactive shell:
#   docker run --gpus all -it --entrypoint bash vhgpt

FROM nvidia/cuda:12.8.0-runtime-ubuntu24.04

# Avoid interactive prompts during build
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1

# System deps
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 \
    python3-pip \
    python3-dev \
    && rm -rf /var/lib/apt/lists/*

# Python deps — inference only
RUN pip3 install --no-cache-dir --break-system-packages \
    torch>=2.4.0 \
    numpy>=1.26.0 \
    warp-lang>=1.4.0 \
    transformers>=4.45.0 \
    tiktoken>=0.7.0

# Copy package
WORKDIR /app
COPY . /app/

# Install vhgt package
RUN pip3 install --no-cache-dir --break-system-packages -e .

# Checkpoint mount point
VOLUME /models

# Default: run inference engine
ENTRYPOINT ["python3", "-m", "vhgt.inference.engine"]
CMD ["--help"]
