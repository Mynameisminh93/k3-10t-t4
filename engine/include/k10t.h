/* SPDX-License-Identifier: Apache-2.0 */
/*
 * k10t.h — 10-Trillion-Parameter Kimi-K3-Style Architecture Prototype (C99 + CUDA).
 *
 * Implements the exact architectural building blocks of kimi-k3-in-c scaled to a
 * 10.0T-parameter topology (128 layers: 96 KDA + 32 Gated NoPE MLA, 1200 routed
 * experts top-16 + 2 shared, OCP MXFP4 packed experts, SiTU-GLU, Block AttnRes).
 *
 * IMPORTANT:
 *   Real 10T independent weights cannot be compressed to 50 GB (50 GB / 10T =
 *   0.04 bits/param). This engine uses a deterministic synthetic shared-bank
 *   provider (K10tSynthBank) to map the 10T topology into a configurable memory
 *   budget (e.g., 8 GB RAM, 32 GB dual-T4 VRAM, or 50 GB disk budget) for
 *   architectural verification, kernel testing, and hardware benchmarking.
 */
#ifndef K10T_H
#define K10T_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define K10T_MXFP4_GROUP 32
#define K10T_MAX_TOPK    64

typedef struct {
    int   hidden;          /* 10240 */
    int   n_layers;        /* 128   */
    int   vocab;           /* 163840 */
    float rms_eps;         /* 1e-5  */

    /* Kimi Delta Attention (96 of 128 layers) */
    int   kda_heads;       /* 128   */
    int   kda_head_dim;    /* 128   */
    int   conv_k;          /* 4     */
    float gate_lb;         /* -5.0  */

    /* Gated NoPE MLA (32 of 128 layers: every 4th layer) */
    int   n_heads;         /* 128   */
    int   q_lora;          /* 2048  */
    int   kv_lora;         /* 512   */
    int   qk_nope;         /* 128   */
    int   qk_rope;         /* 64 (present, never rotated) */
    int   v_head;          /* 128   */

    /* Stable LatentMoE (127 of 128 layers) */
    int   n_experts;       /* 1200  */
    int   topk;            /* 16    */
    int   n_shared;        /* 2     */
    int   latent;          /* 5120  */
    int   moe_inter;       /* 4096  */
    float routed_scale;    /* 1.0   */
    int   moe_renorm;      /* 1     */

    /* Dense layer 0 */
    int   first_dense;     /* 1     */
    int   dense_inter;     /* 40960 */

    /* Block Attention Residuals & SiTU-GLU */
    int   attn_res_block;  /* 16    */
    float situ_b1;         /* 4.0   */
    float situ_b2;         /* 25.0  */
} K10tCfg;

typedef struct {
    uint64_t embed_params;
    uint64_t lm_head_params;
    uint64_t attn_params;
    uint64_t dense_ffn_params;
    uint64_t shared_moe_params;
    uint64_t routed_expert_params;
    uint64_t total_params;
    uint64_t active_params_per_tok;

    double   bf16_total_tb;
    double   mxfp4_checkpoint_tb;
    double   bitnet_158_tb;
    double   trunk_bf16_gb;
    double   one_expert_mxfp4_mb;
    double   active_mxfp4_gb_per_tok;
    double   bits_per_param_at_50gb;
} K10tLedger;

/* Default 10.0T Kimi-K3-style configuration. */
K10tCfg k10t_default_10t_cfg(void);

/* Small test configuration for fast unit verification. */
K10tCfg k10t_tiny_test_cfg(void);

/* Layer type predicates (0-based layer index). */
int k10t_is_mla(const K10tCfg *c, int layer);
int k10t_is_kda(const K10tCfg *c, int layer);
int k10t_is_dense(const K10tCfg *c, int layer);

/* Compute exact parameter counts and memory/compression ledger. */
K10tLedger k10t_compute_ledger(const K10tCfg *c);
void       k10t_print_ledger(const K10tCfg *c);

/* ---- Core C99 kernels (matching kimi-k3-in-c invariants) ---- */
void k10t_rmsnorm(float *y, const float *x, const float *w, int n, float eps);
void k10t_situ_glu(float *y, const float *x, int n, float b1, float b2);
void k10t_shortconv(float *y, const float *x, const float *w, float *state,
                    int channels, int k, int T);
void k10t_kda_decay(float *g, float *alpha, const float *z, const float *A_log,
                    const float *dt_bias, int H, int D, float lb);
void k10t_kda_step(float *S, float *o, const float *q, const float *k,
                   const float *v, const float *alpha, float beta, int dk, int dv);
void k10t_router(int *idx, float *w, const float *x, const float *W,
                 const float *bias, int hidden, int n_experts, int topk,
                 int renorm, float routed_scale);
void k10t_attn_res(float *out, const float *src, const float *fold,
                   int nsrc, int n, float eps);
void k10t_mla_single_step(float *out, const float *q,
                          const float *k_cache, const float *v_cache,
                          const float *k_rope_cache, const float *gate,
                          int n_heads, int qk_nope, int qk_rope, int v_head,
                          int seq_len);

void k10t_matmul_f32(float *y, const float *x, const float *W, int in, int out);
void k10t_mxfp4_dequant(float *out, const unsigned char *packed,
                        const unsigned char *scales, int rows, int pcols, int group);
void k10t_matmul_mxfp4(float *y, const float *x, const unsigned char *packed,
                       const unsigned char *scales, int in, int rows, int group);

/* ---- Synthetic Shared-Bank 10T Weight Provider ---- */
typedef struct {
    int            n_tiles;      /* number of physical MXFP4 expert tiles in RAM/VRAM */
    int            latent;
    int            moe_inter;
    size_t         tile_p_bytes; /* packed bytes per matrix */
    size_t         tile_s_bytes; /* scale bytes per matrix */
    unsigned char *p1_pool;      /* [n_tiles][moe_inter * latent / 2] */
    unsigned char *s1_pool;      /* [n_tiles][moe_inter * (latent/32)] */
    unsigned char *p3_pool;
    unsigned char *s3_pool;
    unsigned char *p2_pool;      /* [n_tiles][latent * moe_inter / 2] */
    unsigned char *s2_pool;
    size_t         total_bytes;
} K10tSynthBank;

int  k10t_synth_init(K10tSynthBank *b, int latent, int moe_inter, int n_tiles, uint64_t seed);
void k10t_synth_free(K10tSynthBank *b);

/* Deterministic hash mapping (layer, expert_id) -> physical tile index [0, n_tiles). */
int  k10t_synth_map(const K10tSynthBank *b, int layer, int expert_id);

/* Execute one routed MoE expert directly from packed MXFP4 in the synthetic bank. */
void k10t_synth_run_expert(const K10tSynthBank *b, int layer, int expert_id,
                           const float *x_latent, float *y_latent,
                           float *buf_gate_up, float *buf_act,
                           float b1, float b2);

/* Optional CUDA dual-T4 acceleration hooks. */
int  k10t_cuda_init(void);
void k10t_cuda_shutdown(void);
int  k10t_cuda_is_active(void);
int  k10t_cuda_matmul_mxfp4(float *y, const float *x,
                            const unsigned char *packed,
                            const unsigned char *scales,
                            int in, int rows, int group);

#ifdef __cplusplus
}
#endif

#endif /* K10T_H */
