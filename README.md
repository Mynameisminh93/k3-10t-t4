# k5t — 5-Trillion-Parameter 4-Bit MXFP4 Mixture-of-Experts Engine in Rust

A pure-Rust (`std`-only, zero external dependencies) **5.0-trillion-parameter Mixture-of-Experts (MoE)** inference prototype using **4-bit OCP MXFP4 packed quantization** (E2M1 nibbles + E8M0 power-of-two scale per 32 weights), **Kimi Delta Attention (KDA)**, **Gated NoPE MLA**, and **SiTU-GLU**.

Also includes `kaggle/` for running real open-weight uncensored sparse MoE models (`≤ 25 GB` disk, `30+ tok/s`) on **Kaggle 2× NVIDIA T4**.

## Why 5T independent weights cannot fit in 25 GB

| Representation | Size for 5.0T params | Bits / param | Notes |
|---|---:|---:|---|
| BF16 | ~9.94 TB | 16.00 | Uncompressed weights |
| OCP MXFP4 | ~2.64 TB | 4.25 | 4-bit E2M1 nibbles + 1 byte E8M0 scale per 32 weights |
| **25 GB budget** | **25 GB** | **0.04** | Impossible for 5T independent learned weights; `k5t` uses a deterministic synthetic 4-bit shared bank (`SynthBankMxfp4`) to run the 5T topology inside ≤ 25 GB |

## Quick Start

```bash
cargo test
cargo run --release -- --ledger --bench --tiles 4 --experts 8
```

## Verification (`cargo test`)
- `test_5t_ledger`: verifies the `4.969T` parameter count and 25 GB compression ratio (`0.0403 bits/param`).
- `test_mxfp4_matmul_exactness`: verifies `matmul_mxfp4` matches FP32 dequantization within `< 1e-6`.
- `test_invariant1_kda_decay_per_head`: verifies `A_log` is indexed per head.
- `test_invariant2_mla_full_head_scale`: verifies NoPE MLA softmax is scaled by `(qk_nope + qk_rope)^-0.5`.
- `test_invariant3_router_unbiased_weights`: verifies MoE router bias steers selection only, while combining weights use unbiased sigmoid scores.
- `test_synth_mxfp4_moe_forward`: verifies deterministic, finite 4-bit MXFP4 MoE forward pass.
