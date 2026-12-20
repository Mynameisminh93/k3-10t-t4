/* SPDX-License-Identifier: Apache-2.0 */
/*
 * test_k10t.c — Verification suite for the K10T 10-Trillion-Parameter Prototype.
 * Gates all 3 kimi-k3-in-c architectural invariants + MXFP4 exactness + ledger.
 */
#include "k10t.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void test_ledger(void) {
    K10tCfg c = k10t_default_10t_cfg();
    K10tLedger L = k10t_compute_ledger(&c);
    assert(L.total_params > 9900000000000ULL && L.total_params < 10500000000000ULL);
    assert(L.bits_per_param_at_50gb < 0.05 && L.bits_per_param_at_50gb > 0.03);
    printf("  PASS  10T parameter ledger (%.3f T params, %.4f bits/param @ 50 GB)\n",
           (double)L.total_params / 1e12, L.bits_per_param_at_50gb);
}

static void test_invariant1_kda_decay_per_head(void) {
    /* A_log must be indexed per head h, NOT per channel h*D+d. */
    int H = 2, D = 4;
    float z[8]       = {1, 1, 1, 1, 1, 1, 1, 1};
    float dt_bias[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float A_log[2]   = {0.0f, 1.0f};
    float g[8], alpha[8];
    k10t_kda_decay(g, alpha, z, A_log, dt_bias, H, D, -5.0f);

    for (int d = 1; d < D; d++) {
        assert(fabsf(g[d] - g[0]) < 1e-6f);
        assert(fabsf(g[D + d] - g[D]) < 1e-6f);
    }
    assert(fabsf(g[D] - g[0]) > 0.2f);
    printf("  PASS  invariant 1: KDA A_log indexed per head\n");
}

static void test_invariant2_mla_full_head_scale(void) {
    /* Softmax scale must be (qk_nope + qk_rope)^-0.5, NOT qk_nope^-0.5. */
    int n_heads = 1, qk_nope = 2, qk_rope = 2, v_head = 1, seq_len = 2;
    float q[4] = {1.0f, 0.0f, 0.0f, 0.0f};
    float k_cache[4] = {2.0f, 0.0f, 0.0f, 0.0f}; /* t=0: dot=2, t=1: dot=0 */
    float k_rope_cache[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float v_cache[2] = {1.0f, 0.0f};
    float out[1] = {0.0f};

    k10t_mla_single_step(out, q, k_cache, v_cache, k_rope_cache, NULL,
                         n_heads, qk_nope, qk_rope, v_head, seq_len);
    /* scale = (2+2)^-0.5 = 0.5 -> s0 = 1.0, s1 = 0.0 -> softmax[0] = e/(e+1) */
    float expected = expf(1.0f) / (expf(1.0f) + 1.0f);
    assert(fabsf(out[0] - expected) < 1e-5f);
    printf("  PASS  invariant 2: NoPE MLA softmax scaled by (qk_nope + qk_rope)^-0.5\n");
}

static void test_invariant3_router_unbiased_weights(void) {
    /* Bias reorders selection, but combining weights come from UNBIASED sigmoid. */
    int hidden = 2, n_experts = 3, topk = 2;
    float x[2] = {1.0f, 0.0f};
    /* logits: e0=2.0, e1=0.0, e2=-2.0 */
    float W[6] = {2.0f, 0.0f,  0.0f, 0.0f,  -2.0f, 0.0f};
    /* Huge bias on e2 forces selection of {e2, e0} instead of {e0, e1} */
    float bias[3] = {0.0f, 0.0f, 10.0f};
    int idx[2];
    float w[2];
    k10t_router(idx, w, x, W, bias, hidden, n_experts, topk, 0, 1.0f);

    assert(idx[0] == 2 && idx[1] == 0);
    float s2 = 1.0f / (1.0f + expf(2.0f));
    float s0 = 1.0f / (1.0f + expf(-2.0f));
    assert(fabsf(w[0] - s2) < 1e-6f);
    assert(fabsf(w[1] - s0) < 1e-6f);
    printf("  PASS  invariant 3: MoE router bias steers selection only; weights unbiased\n");
}

static void test_mxfp4_exactness(void) {
    int rows = 16, in = 64, pcols = in / 2, ngrp = in / K10T_MXFP4_GROUP;
    unsigned char *packed = (unsigned char *)malloc((size_t)rows * (size_t)pcols);
    unsigned char *scales = (unsigned char *)malloc((size_t)rows * (size_t)ngrp);
    float *deq = (float *)malloc((size_t)rows * (size_t)in * sizeof(float));
    float *x   = (float *)malloc((size_t)in * sizeof(float));
    float *y_ref = (float *)malloc((size_t)rows * sizeof(float));
    float *y_q   = (float *)malloc((size_t)rows * sizeof(float));

    for (int i = 0; i < rows * pcols; i++) packed[i] = (unsigned char)((i * 37 + 11) & 0xFF);
    for (int i = 0; i < rows * ngrp; i++)  scales[i] = (unsigned char)(124 + (i % 7));
    for (int i = 0; i < in; i++)           x[i]      = cosf((float)i * 0.3f);

    k10t_mxfp4_dequant(deq, packed, scales, rows, pcols, K10T_MXFP4_GROUP);
    k10t_matmul_f32(y_ref, x, deq, in, rows);
    k10t_matmul_mxfp4(y_q, x, packed, scales, in, rows, K10T_MXFP4_GROUP);

    float max_err = 0.0f;
    for (int r = 0; r < rows; r++) {
        float err = fabsf(y_ref[r] - y_q[r]);
        if (err > max_err) max_err = err;
    }
    assert(max_err < 1e-6f);
    printf("  PASS  MXFP4 matmul matches FP32 dequant reference (max_err=%.2e)\n", max_err);

    free(packed); free(scales); free(deq); free(x); free(y_ref); free(y_q);
}

static void test_synth_bank_forward(void) {
    K10tCfg c = k10t_tiny_test_cfg();
    K10tSynthBank bank;
    assert(k10t_synth_init(&bank, c.latent, c.moe_inter, 4, 12345ULL) == 0);

    float *x   = (float *)calloc((size_t)c.latent, sizeof(float));
    float *y1  = (float *)calloc((size_t)c.latent, sizeof(float));
    float *y2  = (float *)calloc((size_t)c.latent, sizeof(float));
    float *gu  = (float *)calloc((size_t)(2 * c.moe_inter), sizeof(float));
    float *act = (float *)calloc((size_t)c.moe_inter, sizeof(float));

    for (int i = 0; i < c.latent; i++) x[i] = 0.1f * (float)(i % 7 - 3);
    k10t_synth_run_expert(&bank, 3, 11, x, y1, gu, act, c.situ_b1, c.situ_b2);
    k10t_synth_run_expert(&bank, 3, 11, x, y2, gu, act, c.situ_b1, c.situ_b2);

    for (int i = 0; i < c.latent; i++) {
        assert(isfinite(y1[i]));
        assert(y1[i] == y2[i]); /* deterministic */
    }
    printf("  PASS  synthetic MXFP4 bank forward pass (deterministic & finite)\n");

    free(x); free(y1); free(y2); free(gu); free(act);
    k10t_synth_free(&bank);
}

int main(void) {
    printf("=== K10T Unit Test Suite ===\n");
    test_ledger();
    test_invariant1_kda_decay_per_head();
    test_invariant2_mla_full_head_scale();
    test_invariant3_router_unbiased_weights();
    test_mxfp4_exactness();
    test_synth_bank_forward();
    printf("ALL K10T TESTS PASSED\n");
    return 0;
}
