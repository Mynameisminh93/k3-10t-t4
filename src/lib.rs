//! k5t — 5-Trillion-Parameter Mixture-of-Experts Inference Prototype in Pure Rust
//! with 4-bit OCP MXFP4 packed quantization (E2M1 nibbles + E8M0 scale per 32 weights).

use std::time::Instant;

pub const K5T_MXFP4_GROUP: usize = 32;

const E2M1_LUT: [f32; 16] = [
     0.0,  0.5,  1.0,  1.5,  2.0,  3.0,  4.0,  6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

#[inline]
fn e8m0_scale(sb: u8) -> f32 {
    if sb == 255 {
        return 0.0;
    }
    if sb == 0 {
        return 2.0f32.powi(-127);
    }
    f32::from_bits((sb as u32) << 23)
}

#[derive(Clone, Debug)]
pub struct K5tCfg {
    pub hidden: usize,
    pub n_layers: usize,
    pub vocab: usize,
    pub rms_eps: f32,

    // Kimi Delta Attention (72 of 96 layers)
    pub kda_heads: usize,
    pub kda_head_dim: usize,
    pub gate_lb: f32,

    // Gated NoPE MLA (24 of 96 layers)
    pub n_heads: usize,
    pub q_lora: usize,
    pub kv_lora: usize,
    pub qk_nope: usize,
    pub qk_rope: usize,
    pub v_head: usize,

    // Mixture of Experts (95 of 96 layers)
    pub n_experts: usize,
    pub topk: usize,
    pub n_shared: usize,
    pub latent: usize,
    pub moe_inter: usize,
    pub routed_scale: f32,
    pub moe_renorm: bool,

    // Dense layer 0
    pub first_dense: usize,
    pub dense_inter: usize,

    // SiTU-GLU bounds
    pub situ_b1: f32,
    pub situ_b2: f32,
}

impl K5tCfg {
    /// Default 5.0T-parameter MoE topology.
    pub fn default_5t() -> Self {
        Self {
            hidden: 8192,
            n_layers: 96,
            vocab: 163840,
            rms_eps: 1e-5,
            kda_heads: 96,
            kda_head_dim: 128,
            gate_lb: -5.0,
            n_heads: 96,
            q_lora: 1536,
            kv_lora: 512,
            qk_nope: 128,
            qk_rope: 64,
            v_head: 128,
            n_experts: 1024,
            topk: 16,
            n_shared: 2,
            latent: 4096,
            moe_inter: 4096,
            routed_scale: 1.0,
            moe_renorm: true,
            first_dense: 1,
            dense_inter: 32768,
            situ_b1: 4.0,
            situ_b2: 25.0,
        }
    }

    pub fn tiny_test() -> Self {
        Self {
            hidden: 128,
            n_layers: 8,
            vocab: 256,
            rms_eps: 1e-5,
            kda_heads: 4,
            kda_head_dim: 32,
            gate_lb: -5.0,
            n_heads: 4,
            q_lora: 64,
            kv_lora: 32,
            qk_nope: 16,
            qk_rope: 16,
            v_head: 16,
            n_experts: 16,
            topk: 4,
            n_shared: 2,
            latent: 64,
            moe_inter: 64,
            routed_scale: 1.0,
            moe_renorm: true,
            first_dense: 1,
            dense_inter: 256,
            situ_b1: 4.0,
            situ_b2: 25.0,
        }
    }

    #[inline]
    pub fn is_mla(&self, layer: usize) -> bool {
        layer < self.n_layers && (layer + 1) % 4 == 0
    }
}

#[derive(Clone, Debug)]
pub struct K5tLedger {
    pub total_params: u128,
    pub trunk_params: u128,
    pub routed_expert_params: u128,
    pub active_params_per_tok: u128,
    pub bf16_total_tb: f64,
    pub mxfp4_total_tb: f64,
    pub one_expert_mxfp4_mb: f64,
    pub bits_per_param_at_25gb: f64,
}

pub fn compute_ledger(c: &K5tCfg) -> K5tLedger {
    let h = c.hidden as u128;
    let v = c.vocab as u128;
    let embed_params = v * h;
    let lm_head_params = v * h;

    let mut n_mla = 0u128;
    let mut n_kda = 0u128;
    for i in 0..c.n_layers {
        if c.is_mla(i) {
            n_mla += 1;
        } else {
            n_kda += 1;
        }
    }

    let hd = (c.kda_heads * c.kda_head_dim) as u128;
    let kda_one = 5 * hd * h + (c.kda_head_dim as u128) * h + hd * (c.kda_head_dim as u128) + (c.kda_heads as u128) * h;

    let mla_one = (c.q_lora as u128) * h
        + (c.n_heads as u128) * ((c.qk_nope + c.qk_rope) as u128) * (c.q_lora as u128)
        + ((c.kv_lora + c.qk_rope) as u128) * h
        + (c.n_heads as u128) * ((c.qk_nope + c.v_head) as u128) * (c.kv_lora as u128)
        + 2 * (c.n_heads as u128) * (c.v_head as u128) * h;

    let attn_params = n_kda * kda_one + n_mla * mla_one;
    let dense_ffn_params = (c.first_dense as u128) * 3 * h * (c.dense_inter as u128);

    let n_moe = (c.n_layers - c.first_dense) as u128;
    let shared_one = 3 * h * ((c.moe_inter * c.n_shared) as u128)
        + 2 * h * (c.latent as u128)
        + (c.n_experts as u128) * h;
    let shared_moe_params = n_moe * shared_one;

    let one_expert = 3 * (c.latent as u128) * (c.moe_inter as u128);
    let routed_expert_params = n_moe * (c.n_experts as u128) * one_expert;

    let trunk_params = embed_params + lm_head_params + attn_params + dense_ffn_params + shared_moe_params;
    let total_params = trunk_params + routed_expert_params;
    let active_params_per_tok = trunk_params + n_moe * (c.topk as u128) * one_expert;

    let total_f = total_params as f64;
    let bf16_total_tb = total_f * 2.0 / 1e12;
    // MXFP4: 0.5 bytes/weight + 1 byte E8M0 scale per 32 weights = 0.53125 bytes/weight (4.25 bits/weight)
    let mxfp4_bytes_per_w = 0.5 + 1.0 / (K5T_MXFP4_GROUP as f64);
    let mxfp4_total_tb = (total_f * mxfp4_bytes_per_w) / 1e12;
    let one_expert_mxfp4_mb = ((one_expert as f64) * mxfp4_bytes_per_w) / 1e6;
    let bits_per_param_at_25gb = (25.0e9 * 8.0) / total_f;

    K5tLedger {
        total_params,
        trunk_params,
        routed_expert_params,
        active_params_per_tok,
        bf16_total_tb,
        mxfp4_total_tb,
        one_expert_mxfp4_mb,
        bits_per_param_at_25gb,
    }
}

pub fn print_ledger(c: &K5tCfg) {
    let l = compute_ledger(c);
    println!("=== K5T 5-Trillion-Parameter 4-Bit MXFP4 MoE Ledger ===");
    println!(
        "Topology  : {} layers ({} KDA + {} MLA), hidden={}, vocab={}",
        c.n_layers,
        c.n_layers - c.n_layers / 4,
        c.n_layers / 4,
        c.hidden,
        c.vocab
    );
    println!(
        "MoE       : {} routed experts (top-{}) + {} shared | latent={}, inter={}",
        c.n_experts, c.topk, c.n_shared, c.latent, c.moe_inter
    );
    println!("-------------------------------------------------------");
    println!(
        "Total parameters     : {:>15} ({:.3} T)",
        l.total_params,
        l.total_params as f64 / 1e12
    );
    println!(
        "  Dense trunk + emb  : {:>15} ({:.2} B)",
        l.trunk_params,
        l.trunk_params as f64 / 1e9
    );
    println!(
        "  Routed experts     : {:>15} ({:.3} T, {:.2} MB/expert @ MXFP4)",
        l.routed_expert_params,
        l.routed_expert_params as f64 / 1e12,
        l.one_expert_mxfp4_mb
    );
    println!(
        "Active params/token  : {:>15} ({:.2} B)",
        l.active_params_per_tok,
        l.active_params_per_tok as f64 / 1e9
    );
    println!("-------------------------------------------------------");
    println!("Storage requirements (real independent weights):");
    println!("  BF16 (16-bit)      : {:.2} TB", l.bf16_total_tb);
    println!("  MXFP4 (4.25-bit)   : {:.2} TB", l.mxfp4_total_tb);
    println!(
        "  25 GB budget ratio : {:.4} bits/param (uses synthetic/shared bank)",
        l.bits_per_param_at_25gb
    );
    println!("=======================================================");
}

#[inline]
pub fn sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

pub fn rmsnorm(y: &mut [f32], x: &[f32], w: &[f32], eps: f32) {
    let n = x.len();
    let ss: f64 = x.iter().map(|&v| (v as f64) * (v as f64)).sum();
    let inv = 1.0 / (ss / (n as f64) + (eps as f64)).sqrt();
    for i in 0..n {
        y[i] = ((x[i] as f64) * inv * (w[i] as f64)) as f32;
    }
}

pub fn situ_glu(y: &mut [f32], x: &[f32], n: usize, b1: f32, b2: f32) {
    for i in 0..n {
        let g = x[i];
        let u = x[n + i];
        let a = b1 * (g / b1).tanh() * sigmoid(g);
        let v = b2 * (u / b2).tanh();
        y[i] = a * v;
    }
}

/// Invariant 1: A_log is indexed PER HEAD (`a_log[h]`), not per channel.
pub fn kda_decay(
    g: &mut [f32],
    alpha: &mut [f32],
    z: &[f32],
    a_log: &[f32],
    dt_bias: &[f32],
    h_cnt: usize,
    d_cnt: usize,
    lb: f32,
) {
    for h in 0..h_cnt {
        let a_h = a_log[h].exp();
        for d in 0..d_cnt {
            let idx = h * d_cnt + d;
            let zd = z[idx] + dt_bias[idx];
            let gv = lb * sigmoid(a_h * zd);
            g[idx] = gv;
            alpha[idx] = gv.exp();
        }
    }
}

/// Invariant 2: Gated NoPE MLA uses FULL head width `(qk_nope + qk_rope)^-0.5` scale.
pub fn mla_single_step(
    out: &mut [f32],
    q: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    k_rope_cache: &[f32],
    gate: Option<&[f32]>,
    n_heads: usize,
    qk_nope: usize,
    qk_rope: usize,
    v_head: usize,
    seq_len: usize,
) {
    let q_dim = qk_nope + qk_rope;
    let scale = 1.0f32 / (q_dim as f32).sqrt();
    let mut scores = vec![0.0f32; seq_len];

    for h in 0..n_heads {
        let qh = &q[h * q_dim..(h + 1) * q_dim];
        let mut max_s = -1e30f32;
        for t in 0..seq_len {
            let kt = &k_cache[(t * n_heads + h) * qk_nope..(t * n_heads + h + 1) * qk_nope];
            let kr = &k_rope_cache[t * qk_rope..(t + 1) * qk_rope];
            let mut dot = 0.0f64;
            for d in 0..qk_nope {
                dot += (qh[d] as f64) * (kt[d] as f64);
            }
            for d in 0..qk_rope {
                dot += (qh[qk_nope + d] as f64) * (kr[d] as f64);
            }
            let s = (dot * (scale as f64)) as f32;
            scores[t] = s;
            if s > max_s {
                max_s = s;
            }
        }
        let mut sum_e = 0.0f64;
        for t in 0..seq_len {
            scores[t] = (scores[t] - max_s).exp();
            sum_e += scores[t] as f64;
        }
        let inv = (1.0 / sum_e) as f32;
        let oh = &mut out[h * v_head..(h + 1) * v_head];
        for d in 0..v_head {
            let mut acc = 0.0f64;
            for t in 0..seq_len {
                let vt = v_cache[(t * n_heads + h) * v_head + d];
                acc += ((scores[t] * inv) as f64) * (vt as f64);
            }
            let mut val = acc as f32;
            if let Some(g_vec) = gate {
                val *= sigmoid(g_vec[h * v_head + d]);
            }
            oh[d] = val;
        }
    }
}

/// Invariant 3: MoE router bias steers top-k SELECTION only; combining weights use UNBIASED sigmoid.
pub fn router_topk(
    idx: &mut [usize],
    w: &mut [f32],
    x: &[f32],
    gate_w: &[f32],
    bias: Option<&[f32]>,
    hidden: usize,
    n_experts: usize,
    topk: usize,
    renorm: bool,
    routed_scale: f32,
) {
    let mut scores = vec![0.0f32; n_experts];
    let mut biased = vec![0.0f32; n_experts];

    for e in 0..n_experts {
        let row = &gate_w[e * hidden..(e + 1) * hidden];
        let mut dot = 0.0f64;
        for j in 0..hidden {
            dot += (row[j] as f64) * (x[j] as f64);
        }
        let s = sigmoid(dot as f32);
        scores[e] = s;
        biased[e] = s + bias.map_or(0.0, |b| b[e]);
    }

    for k in 0..topk {
        let mut best = 0usize;
        let mut best_val = -1e30f32;
        for e in 0..n_experts {
            if biased[e] > best_val {
                best_val = biased[e];
                best = e;
            }
        }
        idx[k] = best;
        w[k] = scores[best];
        biased[best] = -1e35;
    }

    if renorm {
        let sum: f64 = w[..topk].iter().map(|&v| v as f64).sum();
        let inv = (routed_scale as f64) / (sum + 1e-20);
        for k in 0..topk {
            w[k] = ((w[k] as f64) * inv) as f32;
        }
    } else {
        for k in 0..topk {
            w[k] *= routed_scale;
        }
    }
}

/// 4-bit OCP MXFP4 dequantization: low nibble = even col, high nibble = odd col.
pub fn dequant_mxfp4(
    out: &mut [f32],
    packed: &[u8],
    scales: &[u8],
    rows: usize,
    in_dim: usize,
    group: usize,
) {
    let pcols = in_dim / 2;
    let ngrp = (in_dim + group - 1) / group;
    for r in 0..rows {
        let pr = &packed[r * pcols..(r + 1) * pcols];
        let sr = &scales[r * ngrp..(r + 1) * ngrp];
        let orow = &mut out[r * in_dim..(r + 1) * in_dim];
        for b in 0..pcols {
            let col = b * 2;
            let sc = e8m0_scale(sr[col / group]);
            let byte = pr[b];
            orow[col] = E2M1_LUT[(byte & 0x0F) as usize] * sc;
            orow[col + 1] = E2M1_LUT[((byte >> 4) & 0x0F) as usize] * sc;
        }
    }
}

pub fn matmul_f32(y: &mut [f32], x: &[f32], w: &[f32], in_dim: usize, rows: usize) {
    for r in 0..rows {
        let row = &w[r * in_dim..(r + 1) * in_dim];
        let mut acc = 0.0f64;
        for c in 0..in_dim {
            acc += (row[c] as f64) * (x[c] as f64);
        }
        y[r] = acc as f32;
    }
}

/// 4-bit OCP MXFP4 packed matvec: multiplies directly from packed 4-bit nibbles without widening.
pub fn matmul_mxfp4(
    y: &mut [f32],
    x: &[f32],
    packed: &[u8],
    scales: &[u8],
    in_dim: usize,
    rows: usize,
    group: usize,
) {
    assert!(in_dim % 2 == 0, "in_dim must be even");
    let pcols = in_dim / 2;
    let ngrp = (in_dim + group - 1) / group;
    for r in 0..rows {
        let pr = &packed[r * pcols..(r + 1) * pcols];
        let sr = &scales[r * ngrp..(r + 1) * ngrp];
        let mut acc = 0.0f64;
        for b in 0..pcols {
            let col = b * 2;
            let sc = e8m0_scale(sr[col / group]);
            let byte = pr[b];
            let w0 = (E2M1_LUT[(byte & 0x0F) as usize] * sc) as f64;
            let w1 = (E2M1_LUT[((byte >> 4) & 0x0F) as usize] * sc) as f64;
            acc += w0 * (x[col] as f64) + w1 * (x[col + 1] as f64);
        }
        y[r] = acc as f32;
    }
}

#[inline]
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e3779b97f4a7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    z ^ (z >> 31)
}

/// Deterministic synthetic 4-bit MXFP4 shared-bank MoE weight provider.
pub struct SynthBankMxfp4 {
    pub n_tiles: usize,
    pub latent: usize,
    pub moe_inter: usize,
    pub p1_pool: Vec<u8>,
    pub s1_pool: Vec<u8>,
    pub p3_pool: Vec<u8>,
    pub s3_pool: Vec<u8>,
    pub p2_pool: Vec<u8>,
    pub s2_pool: Vec<u8>,
    pub total_bytes: usize,
}

impl SynthBankMxfp4 {
    pub fn new(latent: usize, moe_inter: usize, n_tiles: usize, seed: u64) -> Self {
        assert!(latent % 2 == 0 && moe_inter % 2 == 0 && n_tiles > 0);
        let p1_tile = moe_inter * (latent / 2);
        let s1_tile = moe_inter * ((latent + K5T_MXFP4_GROUP - 1) / K5T_MXFP4_GROUP);
        let p2_tile = latent * (moe_inter / 2);
        let s2_tile = latent * ((moe_inter + K5T_MXFP4_GROUP - 1) / K5T_MXFP4_GROUP);

        let mut p1_pool = vec![0u8; n_tiles * p1_tile];
        let mut s1_pool = vec![0u8; n_tiles * s1_tile];
        let mut p3_pool = vec![0u8; n_tiles * p1_tile];
        let mut s3_pool = vec![0u8; n_tiles * s1_tile];
        let mut p2_pool = vec![0u8; n_tiles * p2_tile];
        let mut s2_pool = vec![0u8; n_tiles * s2_tile];

        let mut rng = if seed == 0 { 0x5EED_5000_0004 } else { seed };
        for b in p1_pool.iter_mut().chain(p3_pool.iter_mut()).chain(p2_pool.iter_mut()) {
            *b = (splitmix64(&mut rng) & 0xFF) as u8;
        }
        // Valid small E8M0 exponents (2^-9 .. 2^-6) to keep activations finite
        for s in s1_pool.iter_mut().chain(s3_pool.iter_mut()).chain(s2_pool.iter_mut()) {
            *s = (118 + (splitmix64(&mut rng) & 3)) as u8;
        }

        let total_bytes = p1_pool.len()
            + s1_pool.len()
            + p3_pool.len()
            + s3_pool.len()
            + p2_pool.len()
            + s2_pool.len();

        Self {
            n_tiles,
            latent,
            moe_inter,
            p1_pool,
            s1_pool,
            p3_pool,
            s3_pool,
            p2_pool,
            s2_pool,
            total_bytes,
        }
    }

    #[inline]
    pub fn map_tile(&self, layer: usize, expert_id: usize) -> usize {
        let mut h = ((layer as u64) << 32) ^ (expert_id as u64);
        h ^= h >> 33;
        h = h.wrapping_mul(0xff51afd7ed558ccd);
        h ^= h >> 33;
        (h as usize) % self.n_tiles
    }

    pub fn run_expert(
        &self,
        layer: usize,
        expert_id: usize,
        x_latent: &[f32],
        y_latent: &mut [f32],
        buf_gate_up: &mut [f32],
        buf_act: &mut [f32],
        b1: f32,
        b2: f32,
    ) {
        let tid = self.map_tile(layer, expert_id);
        let p1_tile = self.moe_inter * (self.latent / 2);
        let s1_tile = self.moe_inter * ((self.latent + K5T_MXFP4_GROUP - 1) / K5T_MXFP4_GROUP);
        let p2_tile = self.latent * (self.moe_inter / 2);
        let s2_tile = self.latent * ((self.moe_inter + K5T_MXFP4_GROUP - 1) / K5T_MXFP4_GROUP);

        let (gate_buf, up_buf) = buf_gate_up.split_at_mut(self.moe_inter);
        matmul_mxfp4(
            gate_buf,
            x_latent,
            &self.p1_pool[tid * p1_tile..(tid + 1) * p1_tile],
            &self.s1_pool[tid * s1_tile..(tid + 1) * s1_tile],
            self.latent,
            self.moe_inter,
            K5T_MXFP4_GROUP,
        );
        matmul_mxfp4(
            up_buf,
            x_latent,
            &self.p3_pool[tid * p1_tile..(tid + 1) * p1_tile],
            &self.s3_pool[tid * s1_tile..(tid + 1) * s1_tile],
            self.latent,
            self.moe_inter,
            K5T_MXFP4_GROUP,
        );
        situ_glu(buf_act, buf_gate_up, self.moe_inter, b1, b2);
        matmul_mxfp4(
            y_latent,
            buf_act,
            &self.p2_pool[tid * p2_tile..(tid + 1) * p2_tile],
            &self.s2_pool[tid * s2_tile..(tid + 1) * s2_tile],
            self.moe_inter,
            self.latent,
            K5T_MXFP4_GROUP,
        );
    }
}

pub fn run_bench(cfg: &K5tCfg, n_tiles: usize, n_experts: usize) {
    let bank = SynthBankMxfp4::new(cfg.latent, cfg.moe_inter, n_tiles, 42);
    println!(
        "\nRunning 5T-dimension 4-bit MXFP4 MoE benchmark (latent={}, inter={}, tiles={}, routed={})...",
        cfg.latent, cfg.moe_inter, n_tiles, n_experts
    );
    println!(
        "Synthetic 4-bit bank allocated: {:.2} MB ({} physical tiles -> virtual 97,280 experts)",
        bank.total_bytes as f64 / (1024.0 * 1024.0),
        n_tiles
    );

    let x: Vec<f32> = (0..cfg.latent).map(|i| ((i + 1) as f32 * 0.01).sin()).collect();
    let mut y = vec![0.0f32; cfg.latent];
    let mut acc = vec![0.0f32; cfg.latent];
    let mut gu = vec![0.0f32; 2 * cfg.moe_inter];
    let mut act = vec![0.0f32; cfg.moe_inter];

    let t0 = Instant::now();
    for e in 0..n_experts {
        bank.run_expert(
            e % cfg.n_layers,
            (e * 73) % cfg.n_experts,
            &x,
            &mut y,
            &mut gu,
            &mut act,
            cfg.situ_b1,
            cfg.situ_b2,
        );
        let w = 1.0f32 / (n_experts as f32);
        for i in 0..cfg.latent {
            acc[i] += w * y[i];
        }
    }
    let dt = t0.elapsed().as_secs_f64();
    let max_abs = acc.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
    let finite = acc.iter().all(|v| v.is_finite());

    let bytes_per_expert = bank.total_bytes as f64 / n_tiles as f64;
    let gb_processed = (bytes_per_expert * n_experts as f64) / 1e9;
    println!(
        "Executed {} x 50.3M-param 4-bit MXFP4 experts in {:.3} s ({:.2} ms/expert, {:.2} GB/s eff.)",
        n_experts,
        dt,
        (dt * 1000.0) / n_experts as f64,
        gb_processed / dt
    );
    println!("Output finite: {} | max |y| = {:.6}", if finite { "YES" } else { "NO" }, max_abs);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_5t_ledger() {
        let c = K5tCfg::default_5t();
        let l = compute_ledger(&c);
        assert!(l.total_params > 4_900_000_000_000 && l.total_params < 5_100_000_000_000);
        assert!(l.bits_per_param_at_25gb > 0.039 && l.bits_per_param_at_25gb < 0.041);
    }

    #[test]
    fn test_mxfp4_matmul_exactness() {
        let rows = 16;
        let in_dim = 64;
        let pcols = in_dim / 2;
        let ngrp = in_dim / K5T_MXFP4_GROUP;
        let packed: Vec<u8> = (0..rows * pcols).map(|i| ((i * 37 + 11) & 0xFF) as u8).collect();
        let scales: Vec<u8> = (0..rows * ngrp).map(|i| (124 + (i % 7)) as u8).collect();
        let x: Vec<f32> = (0..in_dim).map(|i| (i as f32 * 0.3).cos()).collect();

        let mut deq = vec![0.0f32; rows * in_dim];
        let mut y_ref = vec![0.0f32; rows];
        let mut y_q = vec![0.0f32; rows];

        dequant_mxfp4(&mut deq, &packed, &scales, rows, in_dim, K5T_MXFP4_GROUP);
        matmul_f32(&mut y_ref, &x, &deq, in_dim, rows);
        matmul_mxfp4(&mut y_q, &x, &packed, &scales, in_dim, rows, K5T_MXFP4_GROUP);

        for r in 0..rows {
            assert!((y_ref[r] - y_q[r]).abs() < 1e-6);
        }
    }

    #[test]
    fn test_invariant1_kda_decay_per_head() {
        let mut g = [0.0f32; 8];
        let mut alpha = [0.0f32; 8];
        let z = [1.0f32; 8];
        let dt_bias = [0.0f32; 8];
        let a_log = [0.0f32, 1.0f32];
        kda_decay(&mut g, &mut alpha, &z, &a_log, &dt_bias, 2, 4, -5.0);
        for d in 1..4 {
            assert!((g[d] - g[0]).abs() < 1e-6);
            assert!((g[4 + d] - g[4]).abs() < 1e-6);
        }
        assert!((g[4] - g[0]).abs() > 0.2);
    }

    #[test]
    fn test_invariant2_mla_full_head_scale() {
        let q = [1.0f32, 0.0, 0.0, 0.0];
        let k_cache = [2.0f32, 0.0, 0.0, 0.0];
        let k_rope = [0.0f32, 0.0, 0.0, 0.0];
        let v_cache = [1.0f32, 0.0];
        let mut out = [0.0f32; 1];
        mla_single_step(&mut out, &q, &k_cache, &v_cache, &k_rope, None, 1, 2, 2, 1, 2);
        let expected = 1.0f32.exp() / (1.0f32.exp() + 1.0);
        assert!((out[0] - expected).abs() < 1e-5);
    }

    #[test]
    fn test_invariant3_router_unbiased_weights() {
        let x = [1.0f32, 0.0];
        let gate_w = [2.0f32, 0.0, 0.0, 0.0, -2.0, 0.0];
        let bias = [0.0f32, 0.0, 10.0];
        let mut idx = [0usize; 2];
        let mut w = [0.0f32; 2];
        router_topk(&mut idx, &mut w, &x, &gate_w, Some(&bias), 2, 3, 2, false, 1.0);
        assert_eq!(idx, [2, 0]);
        assert!((w[0] - 1.0 / (1.0 + 2.0f32.exp())).abs() < 1e-6);
        assert!((w[1] - 1.0 / (1.0 + (-2.0f32).exp())).abs() < 1e-6);
    }

    #[test]
    fn test_synth_mxfp4_moe_forward() {
        let c = K5tCfg::tiny_test();
        let bank = SynthBankMxfp4::new(c.latent, c.moe_inter, 4, 12345);
        let x: Vec<f32> = (0..c.latent).map(|i| 0.1 * ((i % 7) as f32 - 3.0)).collect();
        let mut y1 = vec![0.0f32; c.latent];
        let mut y2 = vec![0.0f32; c.latent];
        let mut gu = vec![0.0f32; 2 * c.moe_inter];
        let mut act = vec![0.0f32; c.moe_inter];

        bank.run_expert(3, 11, &x, &mut y1, &mut gu, &mut act, c.situ_b1, c.situ_b2);
        bank.run_expert(3, 11, &x, &mut y2, &mut gu, &mut act, c.situ_b1, c.situ_b2);

        assert_eq!(y1, y2);
        assert!(y1.iter().all(|v| v.is_finite()));
    }
}
