/* SPDX-License-Identifier: Apache-2.0 */
/*
 * k10t_ops.c — Portable C99 + OpenMP kernels and parameter ledger for k10t.
 * Preserves all three kimi-k3-in-c invariants:
 *   1. A_log indexed per head (not per channel).
 *   2. Gated NoPE MLA softmax scaled by (qk_nope + qk_rope)^-0.5.
 *   3. MoE router bias steers selection only; combining weights use unbiased sigmoid.
 */
#include "k10t.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const float K10T_E2M1[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

static inline float k10t_e8m0_scale(unsigned char sb) {
    if (sb == 255u) return 0.0f;
    if (sb == 0u)   return ldexpf(1.0f, -127);
    union { uint32_t u; float f; } v;
    v.u = ((uint32_t)sb) << 23;
    return v.f;
}

static inline float k10t_sigmoidf(float x) {
    if (x >= 0.0f) {
        float e = expf(-x);
        return 1.0f / (1.0f + e);
    } else {
        float e = expf(x);
        return e / (1.0f + e);
    }
}

K10tCfg k10t_default_10t_cfg(void) {
    K10tCfg c;
    memset(&c, 0, sizeof(c));
    c.hidden         = 10240;
    c.n_layers       = 128;
    c.vocab          = 163840;
    c.rms_eps        = 1e-5f;

    c.kda_heads      = 128;
    c.kda_head_dim   = 128;
    c.conv_k         = 4;
    c.gate_lb        = -5.0f;

    c.n_heads        = 128;
    c.q_lora         = 2048;
    c.kv_lora        = 512;
    c.qk_nope        = 128;
    c.qk_rope        = 64;
    c.v_head         = 128;

    c.n_experts      = 1236;
    c.topk           = 16;
    c.n_shared       = 2;
    c.latent         = 5120;
    c.moe_inter      = 4096;
    c.routed_scale   = 1.0f;
    c.moe_renorm     = 1;

    c.first_dense    = 1;
    c.dense_inter    = 40960;

    c.attn_res_block = 16;
    c.situ_b1        = 4.0f;
    c.situ_b2        = 25.0f;
    return c;
}

K10tCfg k10t_tiny_test_cfg(void) {
    K10tCfg c;
    memset(&c, 0, sizeof(c));
    c.hidden         = 128;
    c.n_layers       = 8;
    c.vocab          = 256;
    c.rms_eps        = 1e-5f;

    c.kda_heads      = 4;
    c.kda_head_dim   = 32;
    c.conv_k         = 4;
    c.gate_lb        = -5.0f;

    c.n_heads        = 4;
    c.q_lora         = 64;
    c.kv_lora        = 32;
    c.qk_nope        = 16;
    c.qk_rope        = 16;
    c.v_head         = 16;

    c.n_experts      = 16;
    c.topk           = 4;
    c.n_shared       = 2;
    c.latent         = 64;
    c.moe_inter      = 64;
    c.routed_scale   = 1.0f;
    c.moe_renorm     = 1;

    c.first_dense    = 1;
    c.dense_inter    = 256;

    c.attn_res_block = 4;
    c.situ_b1        = 4.0f;
    c.situ_b2        = 25.0f;
    return c;
}

int k10t_is_mla(const K10tCfg *c, int layer) {
    /* Every 4th layer (1-based) plus final layer -> 32 MLA + 96 KDA for 128 layers */
    if (layer < 0 || layer >= c->n_layers) return 0;
    return ((layer + 1) % 4 == 0);
}

int k10t_is_kda(const K10tCfg *c, int layer) {
    if (layer < 0 || layer >= c->n_layers) return 0;
    return !k10t_is_mla(c, layer);
}

int k10t_is_dense(const K10tCfg *c, int layer) {
    return (layer >= 0 && layer < c->first_dense);
}

K10tLedger k10t_compute_ledger(const K10tCfg *c) {
    K10tLedger L;
    memset(&L, 0, sizeof(L));

    uint64_t H = (uint64_t)c->hidden;
    uint64_t V = (uint64_t)c->vocab;
    L.embed_params   = V * H;
    L.lm_head_params = V * H;

    int n_mla = 0, n_kda = 0;
    for (int i = 0; i < c->n_layers; i++) {
        if (k10t_is_mla(c, i)) n_mla++;
        else n_kda++;
    }

    /* KDA per-layer params: q,k,v,g,o + f_a,f_b,b */
    uint64_t hd = (uint64_t)c->kda_heads * (uint64_t)c->kda_head_dim;
    uint64_t kda_one = 5u * hd * H + (uint64_t)c->kda_head_dim * H +
                       hd * (uint64_t)c->kda_head_dim + (uint64_t)c->kda_heads * H;

    /* Gated MLA per-layer params: q_a, q_b, kv_a, kv_b, o, g */
    uint64_t mla_one = (uint64_t)c->q_lora * H +
                       (uint64_t)c->n_heads * (uint64_t)(c->qk_nope + c->qk_rope) * (uint64_t)c->q_lora +
                       (uint64_t)(c->kv_lora + c->qk_rope) * H +
                       (uint64_t)c->n_heads * (uint64_t)(c->qk_nope + c->v_head) * (uint64_t)c->kv_lora +
                       2u * (uint64_t)c->n_heads * (uint64_t)c->v_head * H;

    L.attn_params = (uint64_t)n_kda * kda_one + (uint64_t)n_mla * mla_one;

    /* Dense FFN layers */
    L.dense_ffn_params = (uint64_t)c->first_dense * 3u * H * (uint64_t)c->dense_inter;

    /* MoE layers: shared experts + latent down/up + router + routed experts */
    int n_moe = c->n_layers - c->first_dense;
    uint64_t shared_one = 3u * H * (uint64_t)(c->moe_inter * c->n_shared) +
                          2u * H * (uint64_t)c->latent +
                          (uint64_t)c->n_experts * H;
    L.shared_moe_params = (uint64_t)n_moe * shared_one;

    uint64_t one_expert = 3u * (uint64_t)c->latent * (uint64_t)c->moe_inter;
    L.routed_expert_params = (uint64_t)n_moe * (uint64_t)c->n_experts * one_expert;

    uint64_t trunk_params = L.embed_params + L.lm_head_params + L.attn_params +
                            L.dense_ffn_params + L.shared_moe_params;
    L.total_params = trunk_params + L.routed_expert_params;
    L.active_params_per_tok = trunk_params + (uint64_t)n_moe * (uint64_t)c->topk * one_expert;

    /* Storage figures */
    L.bf16_total_tb       = (double)L.total_params * 2.0 / 1e12;
    L.trunk_bf16_gb       = (double)trunk_params * 2.0 / 1e9;
    L.one_expert_mxfp4_mb = (double)one_expert * (0.5 + 1.0 / (double)K10T_MXFP4_GROUP) / 1e6;
    L.mxfp4_checkpoint_tb = ((double)trunk_params * 2.0 +
                             (double)L.routed_expert_params * (0.5 + 1.0 / (double)K10T_MXFP4_GROUP)) / 1e12;
    L.bitnet_158_tb       = (double)L.total_params * (1.58 / 8.0) / 1e12;
    L.active_mxfp4_gb_per_tok = ((double)trunk_params * 2.0 +
                                 (double)((uint64_t)n_moe * (uint64_t)c->topk * one_expert) *
                                 (0.5 + 1.0 / (double)K10T_MXFP4_GROUP)) / 1e9;
    L.bits_per_param_at_50gb  = (50.0e9 * 8.0) / (double)L.total_params;
    return L;
}

void k10t_print_ledger(const K10tCfg *c) {
    K10tLedger L = k10t_compute_ledger(c);
    printf("=== K10T Architecture & Compression Ledger ===\n");
    printf("Topology  : %d layers (%d KDA + %d MLA), hidden=%d, vocab=%d\n",
           c->n_layers, c->n_layers - c->n_layers / 4, c->n_layers / 4, c->hidden, c->vocab);
    printf("MoE       : %d routed experts (top-%d) + %d shared | latent=%d, inter=%d\n",
           c->n_experts, c->topk, c->n_shared, c->latent, c->moe_inter);
    printf("----------------------------------------------\n");
    printf("Total parameters     : %15llu (%.3f T)\n",
           (unsigned long long)L.total_params, (double)L.total_params / 1e12);
    printf("  Dense trunk + emb  : %15llu (%.2f B, %.2f GB @ BF16)\n",
           (unsigned long long)(L.total_params - L.routed_expert_params),
           (double)(L.total_params - L.routed_expert_params) / 1e9, L.trunk_bf16_gb);
    printf("  Routed experts     : %15llu (%.3f T, %.2f MB/expert @ MXFP4)\n",
           (unsigned long long)L.routed_expert_params,
           (double)L.routed_expert_params / 1e12, L.one_expert_mxfp4_mb);
    printf("Active params/token  : %15llu (%.2f B, %.2f GB read/tok)\n",
           (unsigned long long)L.active_params_per_tok,
           (double)L.active_params_per_tok / 1e9, L.active_mxfp4_gb_per_tok);
    printf("----------------------------------------------\n");
    printf("Storage requirements (real independent weights):\n");
    printf("  BF16 (16-bit)      : %.2f TB\n", L.bf16_total_tb);
    printf("  MXFP4 (4.25-bit)   : %.2f TB\n", L.mxfp4_checkpoint_tb);
    printf("  1.58-bit ternary   : %.2f TB\n", L.bitnet_158_tb);
    printf("  50 GB budget ratio : %.4f bits/param (requires synthetic/shared bank)\n",
           L.bits_per_param_at_50gb);
    printf("==============================================\n");
}

void k10t_rmsnorm(float *y, const float *x, const float *w, int n, float eps) {
    double ss = 0.0;
    for (int i = 0; i < n; i++) ss += (double)x[i] * (double)x[i];
    double inv = 1.0 / sqrt(ss / (double)n + (double)eps);
    for (int i = 0; i < n; i++) y[i] = (float)((double)x[i] * inv * (double)w[i]);
}

void k10t_situ_glu(float *y, const float *x, int n, float b1, float b2) {
    for (int i = 0; i < n; i++) {
        float g = x[i];
        float u = x[n + i];
        float a = b1 * tanhf(g / b1) * k10t_sigmoidf(g);
        float v = b2 * tanhf(u / b2);
        y[i] = a * v;
    }
}

void k10t_shortconv(float *y, const float *x, const float *w, float *state,
                    int channels, int k, int T) {
    int hist = k - 1;
    for (int t = 0; t < T; t++) {
        const float *xt = x + (size_t)t * (size_t)channels;
        float *yt = y + (size_t)t * (size_t)channels;
        for (int c = 0; c < channels; c++) {
            const float *wc = w + (size_t)c * (size_t)k;
            float *sc = state ? (state + (size_t)c * (size_t)hist) : NULL;
            double acc = 0.0;
            for (int j = 0; j < hist; j++) {
                float s = sc ? sc[j] : 0.0f;
                acc += (double)s * (double)wc[j];
            }
            acc += (double)xt[c] * (double)wc[hist];
            float val = (float)acc;
            yt[c] = val * k10t_sigmoidf(val); /* fused SiLU */
            if (sc && hist > 0) {
                for (int j = 0; j < hist - 1; j++) sc[j] = sc[j + 1];
                sc[hist - 1] = xt[c];
            }
        }
    }
}

/* Invariant 1: A_log is indexed PER HEAD (A_log[h]), never per channel. */
void k10t_kda_decay(float *g, float *alpha, const float *z, const float *A_log,
                    const float *dt_bias, int H, int D, float lb) {
    for (int h = 0; h < H; h++) {
        float a_h = expf(A_log[h]);
        for (int d = 0; d < D; d++) {
            int idx = h * D + d;
            float zd = z[idx] + dt_bias[idx];
            float gv = lb * k10t_sigmoidf(a_h * zd);
            g[idx] = gv;
            alpha[idx] = expf(gv);
        }
    }
}

/* Exact KDA order: 1. decay S, 2. read u = S^T k, 3. delta write, 4. output o = S^T q. */
void k10t_kda_step(float *S, float *o, const float *q, const float *k,
                   const float *v, const float *alpha, float beta, int dk, int dv) {
    /* 1. decay */
    for (int i = 0; i < dk; i++) {
        float a = alpha[i];
        float *Si = S + (size_t)i * (size_t)dv;
        for (int j = 0; j < dv; j++) Si[j] *= a;
    }
    /* 2. read u = S^T k, and 3. write S += k * (beta * (v - u))^T */
    float *delta = (float *)malloc((size_t)dv * sizeof(float));
    if (!delta) abort();
    for (int j = 0; j < dv; j++) {
        double u = 0.0;
        for (int i = 0; i < dk; i++) u += (double)S[(size_t)i * (size_t)dv + j] * (double)k[i];
        delta[j] = beta * (v[j] - (float)u);
    }
    for (int i = 0; i < dk; i++) {
        float ki = k[i];
        float *Si = S + (size_t)i * (size_t)dv;
        for (int j = 0; j < dv; j++) Si[j] += ki * delta[j];
    }
    free(delta);
    /* 4. output o = S^T q from UPDATED state */
    for (int j = 0; j < dv; j++) {
        double acc = 0.0;
        for (int i = 0; i < dk; i++) acc += (double)S[(size_t)i * (size_t)dv + j] * (double)q[i];
        o[j] = (float)acc;
    }
}

/* Invariant 2: Gated NoPE MLA uses FULL head width (qk_nope + qk_rope)^-0.5 scale. */
void k10t_mla_single_step(float *out, const float *q,
                          const float *k_cache, const float *v_cache,
                          const float *k_rope_cache, const float *gate,
                          int n_heads, int qk_nope, int qk_rope, int v_head,
                          int seq_len) {
    int q_dim = qk_nope + qk_rope;
    float scale = 1.0f / sqrtf((float)q_dim);
    float *scores = (float *)malloc((size_t)seq_len * sizeof(float));
    if (!scores) abort();

    for (int h = 0; h < n_heads; h++) {
        const float *qh = q + (size_t)h * (size_t)q_dim;
        float max_s = -1e30f;
        for (int t = 0; t < seq_len; t++) {
            const float *kt = k_cache + ((size_t)t * (size_t)n_heads + (size_t)h) * (size_t)qk_nope;
            const float *kr = k_rope_cache + (size_t)t * (size_t)qk_rope;
            double dot = 0.0;
            for (int d = 0; d < qk_nope; d++) dot += (double)qh[d] * (double)kt[d];
            for (int d = 0; d < qk_rope; d++) dot += (double)qh[qk_nope + d] * (double)kr[d];
            float s = (float)(dot * (double)scale);
            scores[t] = s;
            if (s > max_s) max_s = s;
        }
        double sum_e = 0.0;
        for (int t = 0; t < seq_len; t++) {
            scores[t] = expf(scores[t] - max_s);
            sum_e += (double)scores[t];
        }
        float inv = (float)(1.0 / sum_e);
        float *oh = out + (size_t)h * (size_t)v_head;
        for (int d = 0; d < v_head; d++) {
            double acc = 0.0;
            for (int t = 0; t < seq_len; t++) {
                const float *vt = v_cache + ((size_t)t * (size_t)n_heads + (size_t)h) * (size_t)v_head;
                acc += (double)(scores[t] * inv) * (double)vt[d];
            }
            float val = (float)acc;
            if (gate) val *= k10t_sigmoidf(gate[(size_t)h * (size_t)v_head + d]);
            oh[d] = val;
        }
    }
    free(scores);
}

/* Invariant 3: bias steers top-k SELECTION only; combining weights use UNBIASED sigmoid. */
void k10t_router(int *idx, float *w, const float *x, const float *W,
                 const float *bias, int hidden, int n_experts, int topk,
                 int renorm, float routed_scale) {
    float *scores = (float *)malloc((size_t)n_experts * sizeof(float));
    float *biased = (float *)malloc((size_t)n_experts * sizeof(float));
    if (!scores || !biased) abort();

    for (int e = 0; e < n_experts; e++) {
        const float *row = W + (size_t)e * (size_t)hidden;
        double dot = 0.0;
        for (int j = 0; j < hidden; j++) dot += (double)row[j] * (double)x[j];
        float s = k10t_sigmoidf((float)dot);
        scores[e] = s;
        biased[e] = s + (bias ? bias[e] : 0.0f);
    }

    for (int k = 0; k < topk; k++) {
        int best = -1;
        float best_val = -1e30f;
        for (int e = 0; e < n_experts; e++) {
            if (biased[e] > best_val) {
                best_val = biased[e];
                best = e;
            }
        }
        idx[k] = best;
        w[k]   = scores[best]; /* UNBIASED score */
        biased[best] = -1e35f;
    }

    if (renorm) {
        double sum = 0.0;
        for (int k = 0; k < topk; k++) sum += (double)w[k];
        double inv = (double)routed_scale / (sum + 1e-20);
        for (int k = 0; k < topk; k++) w[k] = (float)((double)w[k] * inv);
    } else {
        for (int k = 0; k < topk; k++) w[k] *= routed_scale;
    }

    free(scores);
    free(biased);
}

void k10t_attn_res(float *out, const float *src, const float *fold,
                   int nsrc, int n, float eps) {
    float *scores = (float *)malloc((size_t)nsrc * sizeof(float));
    if (!scores) abort();

    float max_s = -1e30f;
    for (int s = 0; s < nsrc; s++) {
        const float *xs = src + (size_t)s * (size_t)n;
        double ss = 0.0;
        for (int i = 0; i < n; i++) ss += (double)xs[i] * (double)xs[i];
        double inv = 1.0 / sqrt(ss / (double)n + (double)eps);
        double dot = 0.0;
        for (int i = 0; i < n; i++) dot += ((double)xs[i] * inv) * (double)fold[i];
        scores[s] = (float)dot;
        if (scores[s] > max_s) max_s = scores[s];
    }
    double sum_e = 0.0;
    for (int s = 0; s < nsrc; s++) {
        scores[s] = expf(scores[s] - max_s);
        sum_e += (double)scores[s];
    }
    double inv_e = 1.0 / sum_e;
    for (int i = 0; i < n; i++) {
        double acc = 0.0;
        for (int s = 0; s < nsrc; s++) {
            acc += (scores[s] * inv_e) * (double)src[(size_t)s * (size_t)n + i];
        }
        out[i] = (float)acc;
    }
    free(scores);
}

void k10t_matmul_f32(float *y, const float *x, const float *W, int in, int out) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (out > 64)
#endif
    for (int r = 0; r < out; r++) {
        const float *row = W + (size_t)r * (size_t)in;
        double acc = 0.0;
        for (int c = 0; c < in; c++) acc += (double)row[c] * (double)x[c];
        y[r] = (float)acc;
    }
}

void k10t_mxfp4_dequant(float *out, const unsigned char *packed,
                        const unsigned char *scales, int rows, int pcols, int group) {
    int cols = pcols * 2;
    int ngrp = (cols + group - 1) / group;
    for (int r = 0; r < rows; r++) {
        const unsigned char *pr = packed + (size_t)r * (size_t)pcols;
        const unsigned char *sr = scales + (size_t)r * (size_t)ngrp;
        float *orow = out + (size_t)r * (size_t)cols;
        for (int b = 0; b < pcols; b++) {
            int col = b * 2;
            float sc = k10t_e8m0_scale(sr[col / group]);
            orow[col]     = K10T_E2M1[pr[b] & 0x0Fu] * sc;
            orow[col + 1] = K10T_E2M1[(pr[b] >> 4) & 0x0Fu] * sc;
        }
    }
}

void k10t_matmul_mxfp4(float *y, const float *x, const unsigned char *packed,
                       const unsigned char *scales, int in, int rows, int group) {
#ifdef K10T_USE_CUDA
    if (rows >= 256 && in >= 256 && k10t_cuda_is_active()) {
        if (k10t_cuda_matmul_mxfp4(y, x, packed, scales, in, rows, group) == 0) return;
    }
#endif
    int pcols = in / 2;
    int ngrp  = (in + group - 1) / group;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (rows > 64)
#endif
    for (int r = 0; r < rows; r++) {
        const unsigned char *pr = packed + (size_t)r * (size_t)pcols;
        const unsigned char *sr = scales + (size_t)r * (size_t)ngrp;
        double acc = 0.0;
        for (int b = 0; b < pcols; b++) {
            int col = b * 2;
            float sc = k10t_e8m0_scale(sr[col / group]);
            float w0 = K10T_E2M1[pr[b] & 0x0Fu] * sc;
            float w1 = K10T_E2M1[(pr[b] >> 4) & 0x0Fu] * sc;
            acc += (double)w0 * (double)x[col] + (double)w1 * (double)x[col + 1];
        }
        y[r] = (float)acc;
    }
}
