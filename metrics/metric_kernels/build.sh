#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

ARCH="${CUDA_ARCH:-}"
if [[ -z "$ARCH" ]]; then
    CC=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d '. ')
    ARCH="sm_${CC:-89}"
fi

echo "nvcc -> libmetrics.so (arch=$ARCH)"
nvcc -O3 -std=c++17 \
     -arch="$ARCH" \
     -Xcompiler -fPIC \
     -lineinfo \
     --shared \
     -o libmetrics.so \
     metrics.cu

echo "built: $(ls -la libmetrics.so | awk '{print $5" bytes"}')"
