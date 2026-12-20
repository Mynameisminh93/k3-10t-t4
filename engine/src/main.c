/* SPDX-License-Identifier: Apache-2.0 */
/*
 * main.c — CLI for the K10T 10-Trillion-Parameter Prototype Engine.
 */
#include "k10t.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void usage(const char *prog) {
    printf("Usage: %s [options]\n"
           "  --ledger          Print exact 10T parameter & compression ledger\n"
           "  --bench           Run synthetic-bank 10T MoE MXFP4 benchmark\n"
           "  --tiles N         Number of physical MXFP4 expert tiles in RAM (default: 4)\n"
           "  --experts N       Number of routed expert executions in bench (default: 16)\n"
           "  --cuda            Enable dual-T4 CUDA backend (requires `make cuda`)\n"
           "  --help            Show this help\n", prog);
}

int main(int argc, char **argv) {
    int do_ledger  = 0;
    int do_bench   = 0;
    int use_cuda   = 0;
    int n_tiles    = 4;
    int n_experts  = 16;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--ledger") == 0) do_ledger = 1;
        else if (strcmp(argv[i], "--bench") == 0) do_bench = 1;
        else if (strcmp(argv[i], "--cuda") == 0) use_cuda = 1;
        else if (strcmp(argv[i], "--tiles") == 0 && i + 1 < argc) n_tiles = atoi(argv[++i]);
        else if (strcmp(argv[i], "--experts") == 0 && i + 1 < argc) n_experts = atoi(argv[++i]);
        else if (strcmp(argv[i], "--help") == 0) { usage(argv[0]); return 0; }
        else { fprintf(stderr, "Unknown option: %s\n", argv[i]); usage(argv[0]); return 1; }
    }

    if (!do_ledger && !do_bench) {
        do_ledger = 1;
        do_bench  = 1;
    }

    K10tCfg cfg = k10t_default_10t_cfg();
    if (use_cuda) {
        int nd = k10t_cuda_init();
        if (nd == 0) printf("Note: CUDA not active (built without nvcc or no GPU detected); running on CPU.\n");
    }

    if (do_ledger) {
        k10t_print_ledger(&cfg);
    }

    if (do_bench) {
        printf("\nRunning 10T-dimension MXFP4 expert benchmark (latent=%d, inter=%d, tiles=%d, routed=%d)...\n",
               cfg.latent, cfg.moe_inter, n_tiles, n_experts);
        K10tSynthBank bank;
        if (k10t_synth_init(&bank, cfg.latent, cfg.moe_inter, n_tiles, 42ULL) != 0) {
            fprintf(stderr, "Failed to allocate synthetic MXFP4 bank (%d tiles)\n", n_tiles);
            return 1;
        }
        printf("Synthetic bank allocated: %.2f MB (%d physical tiles -> virtual 152,400 experts)\n",
               (double)bank.total_bytes / (1024.0 * 1024.0), n_tiles);

        float *x   = (float *)calloc((size_t)cfg.latent, sizeof(float));
        float *y   = (float *)calloc((size_t)cfg.latent, sizeof(float));
        float *acc = (float *)calloc((size_t)cfg.latent, sizeof(float));
        float *gu  = (float *)calloc((size_t)(2 * cfg.moe_inter), sizeof(float));
        float *act = (float *)calloc((size_t)cfg.moe_inter, sizeof(float));

        for (int i = 0; i < cfg.latent; i++) x[i] = sinf((float)(i + 1) * 0.01f);

        double t0 = now_sec();
        for (int e = 0; e < n_experts; e++) {
            k10t_synth_run_expert(&bank, e % cfg.n_layers, (e * 73) % cfg.n_experts,
                                  x, y, gu, act, cfg.situ_b1, cfg.situ_b2);
            float w = 1.0f / (float)n_experts;
            for (int i = 0; i < cfg.latent; i++) acc[i] += w * y[i];
        }
        double dt = now_sec() - t0;

        double max_abs = 0.0;
        int finite = 1;
        for (int i = 0; i < cfg.latent; i++) {
            if (!isfinite(acc[i])) finite = 0;
            double a = fabs((double)acc[i]);
            if (a > max_abs) max_abs = a;
        }

        double bytes_per_expert = (double)bank.total_bytes / (double)n_tiles;
        double gb_processed = (bytes_per_expert * (double)n_experts) / 1e9;
        printf("Executed %d x 62.9M-param MXFP4 experts in %.3f s (%.2f ms/expert, %.2f GB/s eff.)\n",
               n_experts, dt, (dt * 1000.0) / (double)n_experts, gb_processed / dt);
        printf("Output finite: %s | max |y| = %.6f\n", finite ? "YES" : "NO", max_abs);

        free(x); free(y); free(acc); free(gu); free(act);
        k10t_synth_free(&bank);
        if (!finite) return 1;
    }

    if (use_cuda) k10t_cuda_shutdown();
    return 0;
}
