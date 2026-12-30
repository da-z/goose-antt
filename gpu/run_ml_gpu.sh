#!/usr/bin/env bash
# Reproducible AnTT-verified Goose-Torch GPU training runner (MNIST + Karpathy nanoGPT).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="/tmp/opencode/goose-ml-bin"
mkdir -p "$BIN" /tmp/opencode/mnist /tmp/opencode/shakespeare
trap 'rm -rf "$BIN"' EXIT

echo "=== 1. Ensuring official MNIST & Tiny Shakespeare datasets in /tmp/opencode ==="
for f in train-images-idx3-ubyte.gz train-labels-idx1-ubyte.gz t10k-images-idx3-ubyte.gz t10k-labels-idx1-ubyte.gz; do
    if [ ! -f "/tmp/opencode/mnist/${f%.gz}" ]; then
        curl -fsSL "https://storage.googleapis.com/cvdf-datasets/mnist/$f" | gunzip > "/tmp/opencode/mnist/${f%.gz}"
    fi
done
if [ ! -f "/tmp/opencode/shakespeare/input.txt" ]; then
    curl -fsSL "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt" -o /tmp/opencode/shakespeare/input.txt
fi

echo "=== 2. Compiling idiomatic Goose GPU kernels + AnTT-verified cores to SPIR-V ==="
"$ROOT/bin/goose-antt" emit-gpu "$ROOT/examples/goose_torch" "$ROOT/gpu/torch_verified_glsl.goose"
"$ROOT/bin/goose-antt" compile-gpu "$ROOT/gpu/nanogpt_kernels.goose" "$ROOT/gpu/nanogpt_shaders.goose" "$ROOT/examples/goose_torch"

echo "=== 3. Building & training MNIST (60K train, 10K test) on GPU ==="
GOOSE_CC=clang "$ROOT/bin/goose" build "$ROOT/gpu/mnist_train_gpu.goose" -o "$BIN/mnist_gpu"
"$BIN/mnist_gpu"

echo "=== 4. Building & training Karpathy nanoGPT (Tiny Shakespeare) on GPU ==="
GOOSE_CC=clang "$ROOT/bin/goose" build "$ROOT/gpu/nanogpt_gpu.goose" -o "$BIN/nanogpt_gpu"
"$BIN/nanogpt_gpu"
