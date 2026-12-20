/* SPDX-License-Identifier: Apache-2.0 */
/*
 * k10t_cuda.cu — Dual-GPU NVIDIA T4 (sm_75) CUDA backend for k10t prototype.
 */
#include "k10t.h"

#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define K10T_CUDA_MAX_DEVS 2
#define K10T_CUDA_BLOCK    256

__constant__ float d_K10T_E2M1[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

__device__ __forceinline__ float k10t_d_e8m0(unsigned char sb) {
    if (sb == 255u) return 0.0f;
    if (sb == 0u)   return ldexpf(1.0f, -127);
    return __uint_as_float(((unsigned int)sb) << 23);
}

__device__ __forceinline__ double warp_sum_d(double v) {
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ double block_sum_d(double v) {
    __shared__ double sm[32];
    int lane = threadIdx.x & 31;
    int wid  = threadIdx.x >> 5;
    v = warp_sum_d(v);
    if (lane == 0) sm[wid] = v;
    __syncthreads();
    int nw = (blockDim.x + 31) >> 5;
    v = (threadIdx.x < nw) ? sm[lane] : 0.0;
    if (wid == 0) v = warp_sum_d(v);
    return v;
}

__global__ void k10t_kernel_mxfp4(float *__restrict__ y,
                                  const float *__restrict__ x,
                                  const unsigned char *__restrict__ packed,
                                  const unsigned char *__restrict__ scales,
                                  int in_dim, int rows, int group) {
    int r = blockIdx.x;
    if (r >= rows) return;
    int pcols = in_dim >> 1;
    int ngrp  = (in_dim + group - 1) / group;
    const unsigned char *pr = packed + (size_t)r * (size_t)pcols;
    const unsigned char *sr = scales + (size_t)r * (size_t)ngrp;
    double acc = 0.0;
    for (int b = threadIdx.x; b < pcols; b += blockDim.x) {
        int col = b << 1;
        unsigned char byte = pr[b];
        float sc = k10t_d_e8m0(sr[col / group]);
        float w0 = d_K10T_E2M1[byte & 0x0Fu] * sc;
        float w1 = d_K10T_E2M1[(byte >> 4) & 0x0Fu] * sc;
        acc += (double)w0 * (double)x[col] + (double)w1 * (double)x[col + 1];
    }
    double sum = block_sum_d(acc);
    if (threadIdx.x == 0) y[r] = (float)sum;
}

typedef struct {
    int          dev_id;
    cudaStream_t stream;
    void        *d_p, *d_s;
    size_t       d_p_cap, d_s_cap;
    float       *d_x, *d_y;
    size_t       d_x_cap, d_y_cap;
} K10tCudaDev;

static int         g_k10t_active = 0;
static int         g_k10t_ndevs  = 0;
static K10tCudaDev g_k10t_devs[K10T_CUDA_MAX_DEVS];

static int grow_buf(void **p, size_t *cap, size_t need) {
    if (need <= *cap) return 0;
    if (*p) cudaFree(*p);
    *p = NULL; *cap = 0;
    size_t sz = need + (need >> 2);
    if (cudaMalloc(p, sz) != cudaSuccess) return -1;
    *cap = sz;
    return 0;
}

int k10t_cuda_init(void) {
    if (g_k10t_active) return g_k10t_ndevs;
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n <= 0) return 0;
    if (n > K10T_CUDA_MAX_DEVS) n = K10T_CUDA_MAX_DEVS;
    memset(g_k10t_devs, 0, sizeof(g_k10t_devs));
    for (int i = 0; i < n; i++) {
        if (cudaSetDevice(i) != cudaSuccess) { k10t_cuda_shutdown(); return 0; }
        g_k10t_devs[i].dev_id = i;
        if (cudaStreamCreate(&g_k10t_devs[i].stream) != cudaSuccess) { k10t_cuda_shutdown(); return 0; }
        cudaDeviceProp prop;
        cudaGetDeviceProperties(&prop, i);
        printf("k10t_cuda: GPU %d = %s (sm_%d%d, %.2f GB VRAM)\n",
               i, prop.name, prop.major, prop.minor,
               (double)prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0));
        g_k10t_ndevs++;
    }
    g_k10t_active = (g_k10t_ndevs > 0);
    return g_k10t_ndevs;
}

void k10t_cuda_shutdown(void) {
    for (int i = 0; i < g_k10t_ndevs; i++) {
        cudaSetDevice(g_k10t_devs[i].dev_id);
        if (g_k10t_devs[i].d_p) cudaFree(g_k10t_devs[i].d_p);
        if (g_k10t_devs[i].d_s) cudaFree(g_k10t_devs[i].d_s);
        if (g_k10t_devs[i].d_x) cudaFree(g_k10t_devs[i].d_x);
        if (g_k10t_devs[i].d_y) cudaFree(g_k10t_devs[i].d_y);
        if (g_k10t_devs[i].stream) cudaStreamDestroy(g_k10t_devs[i].stream);
    }
    memset(g_k10t_devs, 0, sizeof(g_k10t_devs));
    g_k10t_ndevs  = 0;
    g_k10t_active = 0;
}

int k10t_cuda_is_active(void) { return g_k10t_active; }

int k10t_cuda_matmul_mxfp4(float *y, const float *x,
                           const unsigned char *packed,
                           const unsigned char *scales,
                           int in, int rows, int group) {
    if (!g_k10t_active || rows <= 0 || in <= 0 || (in & 1)) return -1;
    int nd = (rows >= 128 && g_k10t_ndevs > 1) ? g_k10t_ndevs : 1;
    int chunk = (rows + nd - 1) / nd;
    int pcols = in >> 1;
    int ngrp  = (in + group - 1) / group;

    for (int d = 0; d < nd; d++) {
        int r0 = d * chunk;
        int rn = (r0 + chunk > rows) ? (rows - r0) : chunk;
        if (rn <= 0) continue;
        K10tCudaDev *ctx = &g_k10t_devs[d];
        cudaSetDevice(ctx->dev_id);
        size_t pb = (size_t)rn * (size_t)pcols;
        size_t sb = (size_t)rn * (size_t)ngrp;
        size_t xb = (size_t)in * sizeof(float);
        size_t yb = (size_t)rn * sizeof(float);
        if (grow_buf(&ctx->d_p, &ctx->d_p_cap, pb) ||
            grow_buf(&ctx->d_s, &ctx->d_s_cap, sb) ||
            grow_buf((void **)&ctx->d_x, &ctx->d_x_cap, xb) ||
            grow_buf((void **)&ctx->d_y, &ctx->d_y_cap, yb)) {
            return -1;
        }
        cudaMemcpyAsync(ctx->d_x, x, xb, cudaMemcpyHostToDevice, ctx->stream);
        cudaMemcpyAsync(ctx->d_p, packed + (size_t)r0 * (size_t)pcols, pb, cudaMemcpyHostToDevice, ctx->stream);
        cudaMemcpyAsync(ctx->d_s, scales + (size_t)r0 * (size_t)ngrp, sb, cudaMemcpyHostToDevice, ctx->stream);
        k10t_kernel_mxfp4<<<rn, K10T_CUDA_BLOCK, 0, ctx->stream>>>(
            ctx->d_y, ctx->d_x, (const unsigned char *)ctx->d_p, (const unsigned char *)ctx->d_s,
            in, rn, group);
        cudaMemcpyAsync(y + r0, ctx->d_y, yb, cudaMemcpyDeviceToHost, ctx->stream);
    }
    for (int d = 0; d < nd; d++) {
        cudaSetDevice(g_k10t_devs[d].dev_id);
        if (cudaStreamSynchronize(g_k10t_devs[d].stream) != cudaSuccess) return -1;
    }
    return 0;
}
