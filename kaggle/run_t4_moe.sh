#!/usr/bin/env bash
# Standalone Kaggle 2x T4 (sm_75) runner for <=50 GB open-weight MoE at 30+ tok/s.
set -euo pipefail

MODEL_PATH="${1:-}"
PROMPT="${2:-Explain Mixture-of-Experts routing in 5 concise bullet points.}"
LLAMA_DIR="${LLAMA_DIR:-/kaggle/working/llama.cpp}"

if [ -z "$MODEL_PATH" ] || [ ! -f "$MODEL_PATH" ]; then
    echo "Usage: $0 /path/to/model.gguf [prompt]"
    echo "Example: $0 /kaggle/working/models/huihui-ai_Qwen3-30B-A3B-abliterated-Q4_K_M.gguf"
    exit 1
fi

if [ ! -x "$LLAMA_DIR/build/bin/llama-cli" ]; then
    git clone --depth 1 https://github.com/ggml-org/llama.cpp "$LLAMA_DIR"
    cmake -S "$LLAMA_DIR" -B "$LLAMA_DIR/build" \
        -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 -DLLAMA_CURL=OFF
    cmake --build "$LLAMA_DIR/build" --target llama-cli llama-bench -j"$(nproc)"
fi

echo "=== Benchmarking on 2x T4 (CUDA_VISIBLE_DEVICES=0,1) ==="
CUDA_VISIBLE_DEVICES=0,1 "$LLAMA_DIR/build/bin/llama-bench" \
    -m "$MODEL_PATH" -ngl 99 -sm layer -ts 1,1 -fa 1 -p 512 -n 128

echo "=== Generating ==="
CUDA_VISIBLE_DEVICES=0,1 "$LLAMA_DIR/build/bin/llama-cli" \
    -m "$MODEL_PATH" -ngl 99 --split-mode layer --tensor-split 1,1 -fa on \
    -c 8192 -n 256 -p "$PROMPT"
