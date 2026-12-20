/* SPDX-License-Identifier: Apache-2.0 */
#include "k10t.h"

int  k10t_cuda_init(void) { return 0; }
void k10t_cuda_shutdown(void) {}
int  k10t_cuda_is_active(void) { return 0; }
int  k10t_cuda_matmul_mxfp4(float *y, const float *x,
                            const unsigned char *packed,
                            const unsigned char *scales,
                            int in, int rows, int group) {
    (void)y; (void)x; (void)packed; (void)scales; (void)in; (void)rows; (void)group;
    return -1;
}
