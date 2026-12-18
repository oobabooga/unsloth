// SPDX-License-Identifier: AGPL-3.0-only
// rocBLAS reference GEMMs at the llama.cpp prompt shapes: int8 x int8 -> int32 and f16 x f16 -> f32 (compute f32).
// D[rows, tokens] = W[rows, K] * X[K, tokens]; W row-major (rocBLAS: op T on a K x rows column-major matrix).
// usage: bench_blas ROWS K TOKENS [reps]   prints  blas i8|f16 rows K tokens us tops
#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>
#define CK(x) do { auto e_ = (x); if (e_ != 0) { printf("error %d at %s:%d\n", (int) e_, __FILE__, __LINE__); exit(1); } } while (0)
static double run(rocblas_handle h, rocblas_datatype ab, rocblas_datatype cd, rocblas_datatype ct, int rows, int K, int T, int reps) {
    size_t eab = ab == rocblas_datatype_i8_r ? 1 : 2, ecd = 4;
    void *W, *X, *D;
    CK(hipMalloc(&W, (size_t) rows*K*eab)); CK(hipMalloc(&X, (size_t) K*T*eab)); CK(hipMalloc(&D, (size_t) rows*T*ecd));
    CK(hipMemset(W, 1, (size_t) rows*K*eab)); CK(hipMemset(X, 1, (size_t) K*T*eab));
    int32_t ai = 1, bi = 0; float af = 1.0f, bf = 0.0f;
    const void * alpha = ct == rocblas_datatype_i32_r ? (const void *) &ai : (const void *) &af;
    const void * beta  = ct == rocblas_datatype_i32_r ? (const void *) &bi : (const void *) &bf;
    auto call = [&]() {
        CK(rocblas_gemm_ex(h, rocblas_operation_transpose, rocblas_operation_none, rows, T, K, alpha, W, ab, K, X, ab, K, beta,
            D, cd, rows, D, cd, rows, ct, rocblas_gemm_algo_standard, 0, 0));
    };
    for (int i = 0; i < 3; ++i) call();
    CK(hipDeviceSynchronize());
    hipEvent_t e0, e1; CK(hipEventCreate(&e0)); CK(hipEventCreate(&e1));
    std::vector<float> t;
    for (int r = 0; r < reps; ++r) {
        CK(hipEventRecord(e0)); call(); CK(hipEventRecord(e1)); CK(hipEventSynchronize(e1));
        float ms; CK(hipEventElapsedTime(&ms, e0, e1)); t.push_back(ms*1000.0f);
    }
    std::sort(t.begin(), t.end());
    CK(hipFree(W)); CK(hipFree(X)); CK(hipFree(D));
    return t[t.size()/2];
}
int main(int argc, char ** argv) {
    if (argc < 4) { printf("usage: bench_blas ROWS K TOKENS [reps]\n"); return 2; }
    int rows = atoi(argv[1]), K = atoi(argv[2]), T = atoi(argv[3]), reps = argc > 4 ? atoi(argv[4]) : 20;
    rocblas_handle h; CK(rocblas_create_handle(&h));
    double fl = 2.0*rows*K*T;
    double us = run(h, rocblas_datatype_i8_r, rocblas_datatype_i32_r, rocblas_datatype_i32_r, rows, K, T, reps);
    printf("blas i8  rows %6d K %6d tokens %5d us %9.1f tops %7.2f\n", rows, K, T, us, fl/us/1e6);
    us = run(h, rocblas_datatype_f16_r, rocblas_datatype_f32_r, rocblas_datatype_f32_r, rows, K, T, reps);
    printf("blas f16 rows %6d K %6d tokens %5d us %9.1f tops %7.2f\n", rows, K, T, us, fl/us/1e6);
    rocblas_destroy_handle(h);
    return 0;
}
