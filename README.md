# k3-10t-t4 — Kimi-K3-Style 10T Prototype, Dual-T4 CUDA Backend & Kaggle 30+ tok/s MoE Suite

This workspace bundles three complementary components inspired by [`FareedKhan-dev/kimi-k3-in-c`](https://github.com/FareedKhan-dev/kimi-k3-in-c):

1. **Kaggle 2× NVIDIA T4 (≤ 50 GB, 30+ tok/s) Real MoE Setup (`kaggle/`)**
   - Ready-to-run Kaggle notebook (`kaggle/kaggle_2x_t4_moe_30tps.ipynb`) and script (`kaggle/run_t4_moe.sh`) targeting **2× T4 (32 GB VRAM, `sm_75`)**.
   - Runs real open-weight uncensored/abliterated sparse MoE models (`Qwen3-30B-A3B` Q4_K_M ~18.6 GB at ~55–80 tok/s, or `Dolphin-Mixtral-8x7B` Q4_K_M ~26.4 GB at ~30–40 tok/s) entirely within 32 GB VRAM and ≤ 50 GB disk.
2. **10-Trillion-Parameter C99 + CUDA Prototype Engine (`engine/`)**
   - Portable C99 + OpenMP + dual-T4 CUDA (`sm_75`) engine (`bin/k10t`) implementing Kimi K3's exact architecture scaled to **10.02T parameters** (128 layers = 96 KDA + 32 Gated NoPE MLA, 1,236 routed experts top-16 + 2 shared, OCP MXFP4 packed experts, SiTU-GLU, Block AttnRes).
   - Preserves and unit-tests all three `kimi-k3-in-c` invariants:
     1. `A_log` indexed per head, not per channel.
     2. Gated NoPE MLA softmax scaled by `(qk_nope + qk_rope)^-0.5`.
     3. MoE routing bias steers selection only; combining weights use unbiased sigmoid scores.
   - Uses a deterministic synthetic shared-bank MXFP4 provider (`K10tSynthBank`) so the 10T topology can be benchmarked inside any RAM/VRAM budget.
3. **Dual-T4 CUDA Extension for `kimi-k3-in-c` (`../kimi-k3-in-c/src/cuda/`)**
   - Adds `k3_cuda.h`, `k3_cuda.cu` (`sm_75` warp-reduced FP64-accumulating MXFP4/BF16/FP32 matvecs across 2× T4), `k3_cuda_stub.c`, `make cuda`, and `docs/T4_BACKEND.md`.

## Why real 10T weights cannot be compressed into 50 GB

| Representation | Size for 10T params | Bits / param | Notes |
|---|---:|---:|---|
| BF16 | ~20.0 TB | 16.00 | Uncompressed training/trunk precision |
| OCP MXFP4 | ~5.4 TB | 4.25 | Format used by Kimi K3 routed experts |
| 1.58-bit ternary | ~2.0 TB | 1.58 | Extreme sub-2-bit quantization |
| **50 GB budget** | **50 GB** | **0.04** | Impossible for 10T independent learned weights; requires synthetic/shared-bank weights or a ≤ 100B-param real model |

## Quick Start (CPU or Kaggle 2× T4)

```bash
# Build & test the 10T prototype on CPU
cd engine
make && make test
./bin/k10t --ledger --bench

# On Kaggle 2x T4 (sm_75):
make cuda CUDA_ARCH=sm_75
./bin/k10t --cuda --ledger --bench --tiles 8 --experts 32
```
