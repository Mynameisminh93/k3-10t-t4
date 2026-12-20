/* SPDX-License-Identifier: Apache-2.0 */
/*
 * k10t_synth.c — Deterministic synthetic shared-bank MXFP4 weight provider.
 *
 * Maps a 10T-parameter topology (128 layers x 1200 experts) onto a fixed pool
 * of `n_tiles` physical MXFP4 experts in RAM/VRAM so the engine can execute
 * full-dimension 10T forward passes and measure real MXFP4 kernel throughput
 * without requiring 5.5 TB of disk storage.
 */
#include "k10t.h"

#include <stdlib.h>
#include <string.h>

static inline uint64_t splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static void fill_mxfp4_tile(unsigned char *p, size_t p_bytes,
                            unsigned char *s, size_t s_bytes,
                            uint64_t *rng) {
    for (size_t i = 0; i < p_bytes; i++) {
        p[i] = (unsigned char)(splitmix64(rng) & 0xFFu);
    }
    /* Small valid E8M0 exponents around 2^-9..2^-6 (118..121) to keep activations finite. */
    for (size_t i = 0; i < s_bytes; i++) {
        s[i] = (unsigned char)(118u + (splitmix64(rng) & 3u));
    }
}

int k10t_synth_init(K10tSynthBank *b, int latent, int moe_inter, int n_tiles, uint64_t seed) {
    memset(b, 0, sizeof(*b));
    if (latent <= 0 || moe_inter <= 0 || n_tiles <= 0 || (latent & 1) || (moe_inter & 1)) {
        return -1;
    }

    b->n_tiles      = n_tiles;
    b->latent       = latent;
    b->moe_inter    = moe_inter;
    b->tile_p_bytes = (size_t)moe_inter * (size_t)(latent / 2);
    b->tile_s_bytes = (size_t)moe_inter * (size_t)((latent + K10T_MXFP4_GROUP - 1) / K10T_MXFP4_GROUP);

    size_t p2_tile_bytes = (size_t)latent * (size_t)(moe_inter / 2);
    size_t s2_tile_bytes = (size_t)latent * (size_t)((moe_inter + K10T_MXFP4_GROUP - 1) / K10T_MXFP4_GROUP);

    size_t n = (size_t)n_tiles;
    b->p1_pool = (unsigned char *)malloc(n * b->tile_p_bytes);
    b->s1_pool = (unsigned char *)malloc(n * b->tile_s_bytes);
    b->p3_pool = (unsigned char *)malloc(n * b->tile_p_bytes);
    b->s3_pool = (unsigned char *)malloc(n * b->tile_s_bytes);
    b->p2_pool = (unsigned char *)malloc(n * p2_tile_bytes);
    b->s2_pool = (unsigned char *)malloc(n * s2_tile_bytes);

    if (!b->p1_pool || !b->s1_pool || !b->p3_pool || !b->s3_pool || !b->p2_pool || !b->s2_pool) {
        k10t_synth_free(b);
        return -1;
    }

    b->total_bytes = n * (2u * b->tile_p_bytes + 2u * b->tile_s_bytes + p2_tile_bytes + s2_tile_bytes);

    uint64_t rng = seed ? seed : 0xCAFEBABE10700001ULL;
    for (int t = 0; t < n_tiles; t++) {
        fill_mxfp4_tile(b->p1_pool + (size_t)t * b->tile_p_bytes, b->tile_p_bytes,
                        b->s1_pool + (size_t)t * b->tile_s_bytes, b->tile_s_bytes, &rng);
        fill_mxfp4_tile(b->p3_pool + (size_t)t * b->tile_p_bytes, b->tile_p_bytes,
                        b->s3_pool + (size_t)t * b->tile_s_bytes, b->tile_s_bytes, &rng);
        fill_mxfp4_tile(b->p2_pool + (size_t)t * p2_tile_bytes, p2_tile_bytes,
                        b->s2_pool + (size_t)t * s2_tile_bytes, s2_tile_bytes, &rng);
    }
    return 0;
}

void k10t_synth_free(K10tSynthBank *b) {
    if (!b) return;
    free(b->p1_pool); free(b->s1_pool);
    free(b->p3_pool); free(b->s3_pool);
    free(b->p2_pool); free(b->s2_pool);
    memset(b, 0, sizeof(*b));
}

int k10t_synth_map(const K10tSynthBank *b, int layer, int expert_id) {
    uint64_t h = ((uint64_t)(uint32_t)layer << 32) ^ (uint64_t)(uint32_t)expert_id;
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33;
    return (int)(h % (uint64_t)b->n_tiles);
}

void k10t_synth_run_expert(const K10tSynthBank *b, int layer, int expert_id,
                           const float *x_latent, float *y_latent,
                           float *buf_gate_up, float *buf_act,
                           float b1, float b2) {
    int tid = k10t_synth_map(b, layer, expert_id);
    size_t p2_tile_bytes = (size_t)b->latent * (size_t)(b->moe_inter / 2);
    size_t s2_tile_bytes = (size_t)b->latent * (size_t)((b->moe_inter + K10T_MXFP4_GROUP - 1) / K10T_MXFP4_GROUP);

    const unsigned char *p1 = b->p1_pool + (size_t)tid * b->tile_p_bytes;
    const unsigned char *s1 = b->s1_pool + (size_t)tid * b->tile_s_bytes;
    const unsigned char *p3 = b->p3_pool + (size_t)tid * b->tile_p_bytes;
    const unsigned char *s3 = b->s3_pool + (size_t)tid * b->tile_s_bytes;
    const unsigned char *p2 = b->p2_pool + (size_t)tid * p2_tile_bytes;
    const unsigned char *s2 = b->s2_pool + (size_t)tid * s2_tile_bytes;

    /* gate = W1 * x, up = W3 * x */
    k10t_matmul_mxfp4(buf_gate_up,                x_latent, p1, s1, b->latent, b->moe_inter, K10T_MXFP4_GROUP);
    k10t_matmul_mxfp4(buf_gate_up + b->moe_inter, x_latent, p3, s3, b->latent, b->moe_inter, K10T_MXFP4_GROUP);

    /* act = SiTU-GLU([gate | up]) */
    k10t_situ_glu(buf_act, buf_gate_up, b->moe_inter, b1, b2);

    /* y = W2 * act */
    k10t_matmul_mxfp4(y_latent, buf_act, p2, s2, b->moe_inter, b->latent, K10T_MXFP4_GROUP);
}
