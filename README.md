# k5t — 5-Trillion-Parameter 1-Bit Mixture-of-Experts Engine in Rust

A pure-Rust (`std`-only, zero external dependencies) **5.0-trillion-parameter Mixture-of-Experts (MoE)** inference prototype using **1-bit packed quantization** (`+1`/`-1` bit-packed weights with per-group `f32` scales), **Kimi Delta Attention (KDA)**, **Gated NoPE MLA**, and **SiTU-GLU**.

Also includes `kaggle/` for running real open-weight uncensored sparse MoE models (`≤ 25 GB` disk, `30+ tok/s`) on **Kaggle 2× NVIDIA T4**.

## Why 5T independent weights cannot fit in 25 GB

| Representation | Size for 5.0T params | Bits / param | Notes |
|---|---:|---:|---|
| BF16 | ~10.0 TB | 16.00 | Uncompressed weights |
| 1-bit (grp-64 `f32` scale) | ~938 GB | 1.50 | 1 bit/weight + 1 `f32` scale per 64 weights |
| 1-bit (pure) | ~625 GB | 1.00 | Information-theoretic minimum for 1-bit weights |
| **25 GB budget** | **25 GB** | **0.04** | Impossible for 5T independent learned weights; `k5t` uses a deterministic synthetic 1-bit shared bank (`SynthBank1Bit`) to run the 5T topology inside ≤ 25 GB |

## Quick Start

```bash
cargo test
cargo run --release -- --ledger --bench --tiles 4 --experts 8
```

## Verification (`cargo test`)
- `test_5t_ledger`: verifies the 5.006T parameter count and 25 GB compression ratio (`0.0400 bits/param`).
- `test_1bit_matmul_exactness`: verifies `matmul_1bit` matches FP32 dequantization within `< 1e-6`.
- `test_invariant1_kda_decay_per_head`: verifies `A_log` is indexed per head.
- `test_invariant2_mla_full_head_scale`: verifies NoPE MLA softmax is scaled by `(qk_nope + qk_rope)^-0.5`.
- `test_invariant3_router_unbiased_weights`: verifies MoE router bias steers selection only, while combining weights use unbiased sigmoid scores.
- `test_synth_1bit_moe_forward`: verifies deterministic, finite 1-bit MoE forward pass.
