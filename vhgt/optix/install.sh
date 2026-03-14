#!/bin/bash
# VHGT OptiX 9.0 Extension — Build & Install
#
# Run on the Blackwell VM:
#   cd /path/to/VHGT/blackwell-vhgt/vhgt/optix
#   bash install.sh
#
# Prerequisites:
#   - NVIDIA driver R570+ (Blackwell ships with this)
#   - CUDA 12.5+ (nvcc, cudart)
#   - Python 3.10+ with torch installed
#   - Internet access for OptiX SDK download

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"
OPTIX_DIR="${OPTIX_INSTALL_DIR:-/usr/local/optix}"

echo "=== VHGT OptiX 9.0 Build ==="
echo "Script dir: ${SCRIPT_DIR}"

# --- Step 1: Check prerequisites ---

echo ""
echo "--- Checking prerequisites ---"

# CUDA
if ! command -v nvcc &>/dev/null; then
    echo "ERROR: nvcc not found. Install CUDA toolkit."
    exit 1
fi
echo "CUDA: $(nvcc --version | grep release | awk '{print $6}')"

# Python + torch
python3 -c "import torch; print(f'PyTorch: {torch.__version__}, CUDA: {torch.cuda.is_available()}')"

# GPU info
nvidia-smi --query-gpu=name,driver_version,compute_cap --format=csv,noheader

# pybind11
if ! python3 -c "import pybind11" 2>/dev/null; then
    echo "Installing pybind11..."
    pip install pybind11
fi

# --- Step 2: Get OptiX SDK headers ---

if [ ! -f "${OPTIX_DIR}/include/optix.h" ]; then
    echo ""
    echo "--- Installing OptiX SDK headers ---"

    # Try nvidia-optix pip package first
    if pip install nvidia-optix 2>/dev/null; then
        OPTIX_DIR=$(python3 -c "import nvidia.optix; import os; print(os.path.dirname(nvidia.optix.__file__))")
        echo "OptiX from pip: ${OPTIX_DIR}"
    else
        # Download headers from GitHub
        echo "Downloading OptiX headers from github.com/NVIDIA/optix-dev..."
        mkdir -p /usr/local/optix/include
        cd /tmp
        if [ ! -d "optix-dev" ]; then
            git clone --depth 1 https://github.com/NVIDIA/optix-dev.git
        fi
        cp optix-dev/include/*.h /usr/local/optix/include/
        OPTIX_DIR="/usr/local/optix"
        echo "OptiX headers installed to ${OPTIX_DIR}/include/"
    fi
fi

echo "OptiX: ${OPTIX_DIR}/include/optix.h"

# --- Step 3: Build ---

echo ""
echo "--- Building VHGT OptiX extension ---"

mkdir -p "${BUILD_DIR}"
cd "${BUILD_DIR}"

cmake "${SCRIPT_DIR}" \
    -DOptiX_INSTALL_DIR="${OPTIX_DIR}" \
    -DCMAKE_BUILD_TYPE=Release

make -j$(nproc)

echo ""
echo "--- Build complete ---"
echo "Extension: $(find ${BUILD_DIR} -name 'vhgt_optix_ext*.so' | head -1)"
echo "OptiX IR:  ${BUILD_DIR}/programs.optixir"

# --- Step 4: Install into Python path ---

echo ""
echo "--- Installing ---"

# Copy to vhgt/optix/ directory (next to engine.py)
EXT_FILE=$(find "${BUILD_DIR}" -name 'vhgt_optix_ext*.so' | head -1)
IR_FILE="${BUILD_DIR}/programs.optixir"

if [ -f "${EXT_FILE}" ]; then
    cp "${EXT_FILE}" "${SCRIPT_DIR}/"
    cp "${IR_FILE}" "${SCRIPT_DIR}/"
    echo "Installed to ${SCRIPT_DIR}/"
fi

# --- Step 5: Verify ---

echo ""
echo "--- Verification ---"

cd "${SCRIPT_DIR}/../.."  # repo root
python3 -c "
import sys
sys.path.insert(0, '.')
from vhgt.optix.engine import OptiXRTCoreEngine
print('OptiX engine import: OK')

# Quick sanity check
import torch
engine = OptiXRTCoreEngine(in_features=64, out_features=64, num_waves=72, mesh_resolution=32)
x = torch.randn(1, 4, 64, device='cuda')
y = engine(x)
print(f'Forward pass: input {x.shape} -> output {y.shape}')
print(f'Output norm: {y.norm().item():.4f}')
print('VERIFICATION PASSED')
"

echo ""
echo "=== VHGT OptiX build complete ==="
