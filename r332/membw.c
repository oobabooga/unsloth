// SPDX-License-Identifier: AGPL-3.0-only
// read bandwidth of all threads over 4 GiB (sum of 64-bit words), best of 5: the patch only pays when expert reads are not DRAM bound
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
int main(void) {
    const size_t n = (size_t) 1 << 29; uint64_t * a = malloc(n*8), s = 0; double best = 0;
#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; i++) a[i] = i;
    for (int r = 0; r < 5; r++) {
        const double t = omp_get_wtime();
#pragma omp parallel for simd schedule(static) reduction(+ : s)
        for (size_t i = 0; i < n; i++) s += a[i];
        const double b = n*8/(omp_get_wtime() - t)/1e9; if (b > best) best = b;
    }
    printf("read %.1f GB/s with %d threads (%llu)\n", best, omp_get_max_threads(), (unsigned long long) s & 1); return 0;
}
