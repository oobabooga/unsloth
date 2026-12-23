"""edits of ggml/src/ggml-cuda/fattn-tile.cuh: the exact value sums of the head 512 prompt kernels are kept in the output of the kernel"""
FOLD='''
#if defined(GGML_USE_HIP) && defined(FAST_FP16_AVAILABLE)
    // The fp32 totals of the largest kernels do not fit into the registers next to the values of a KV tile. They are kept in the
    // output of this block instead: every FATTN_TILE_SUM_CELLS cells the fp16 sum in the registers is added to them.
    float KQ_max_sum[cpw];
    int   n_sums     = 0;
    int   cells_left = n_head_log2 & FATTN_FP16_SUM_BIT ? INT_MAX : FATTN_TILE_SUM_CELLS;
    auto add_to_dst = [&]() {
#pragma unroll
        for (int jc0 = 0; jc0 < cpw; ++jc0) {
            const int jc = jc0 + threadIdx.y*cpw;
            const int j  = jc / ncols2;
            const int c  = jc % ncols2;
            if (col_Q_0 + j < int(ne01.z)) {
                float * dst_col = dst + int64_t(((sequence*int(ne01.z) + col_Q_0 + j)*ne02 + head0 + c)*gridDim.y + blockIdx.y)*DV;
                const float scale_sum = n_sums == 0 ? 0.0f : expf(KQ_max_sum[jc0] - KQ_max[jc0]);
                constexpr int cpy_ne_D = cpy_ne/2 < (DVp/2)/warp_size ? cpy_ne/2 : (DVp/2)/warp_size;
#pragma unroll
                for (int i0 = 0; i0 < DVp/2; i0 += warp_size*cpy_ne_D) {
                    __align__(16) float2 tmp[cpy_ne_D] = {{0.0f, 0.0f}};
                    float * dst_i = &dst_col[2*i0 + threadIdx.x*(2*cpy_ne_D)];
                    if (n_sums != 0) {
                        ggml_cuda_memcpy_1<sizeof(tmp)>(tmp, dst_i);
                    }
#pragma unroll
                    for (int i1 = 0; i1 < cpy_ne_D; ++i1) {
                        half2 & val = VKQ[jc0*((DVp/2)/warp_size) + i0/warp_size + i1];
                        const float2 val_f2 = __half22float2(val);
                        tmp[i1].x = tmp[i1].x*scale_sum + val_f2.x;
                        tmp[i1].y = tmp[i1].y*scale_sum + val_f2.y;
                        val = make_half2(0.0f, 0.0f);
                    }
                    ggml_cuda_memcpy_1<sizeof(tmp)>(dst_i, tmp);
                }
            }
            KQ_max_sum[jc0] = KQ_max[jc0];
        }
        n_sums++;
        cells_left = FATTN_TILE_SUM_CELLS;
    };
#endif // defined(GGML_USE_HIP) && defined(FAST_FP16_AVAILABLE)
'''
STEP='''#if defined(GGML_USE_HIP) && defined(FAST_FP16_AVAILABLE)
            if constexpr (dst_sum) {
                if ((cells_left -= nbatch_fa) <= 0) {
                    add_to_dst();
                }
            }
#endif // defined(GGML_USE_HIP) && defined(FAST_FP16_AVAILABLE)
'''
def d(cells):
    return [("static constexpr __host__ __device__ bool ggml_cuda_fattn_tile_fp32_sum(const int ncols1) {\n    return ncols1 > 1;\n}\n",
     "static constexpr __host__ __device__ bool ggml_cuda_fattn_tile_fp32_sum(const int ncols1) {\n    return ncols1 > 1;\n}\n\n#define FATTN_TILE_SUM_CELLS %d\n"%cells),
     ("    constexpr bool fp32_sum = ggml_cuda_fattn_tile_fp32_sum(ncols1);\n","    constexpr bool dst_sum  = ggml_cuda_fattn_tile_fp32_sum(ncols1) && !use_sparse && np == 1 && DKQ == 512 && DV == 512 && cpw >= 2;\n    constexpr bool fp32_sum = ggml_cuda_fattn_tile_fp32_sum(ncols1) && !dst_sum;\n"),
     ("\n    // Main loop over KV cache:\n",FOLD+"\n    // Main loop over KV cache:\n"),
     ("            k_VKQ_0 += gridDim.y*nbatch_fa;\n        }\n        if (k_VKQ_0 < k_VKQ_max) {",STEP+"            k_VKQ_0 += gridDim.y*nbatch_fa;\n        }\n        if (k_VKQ_0 < k_VKQ_max) {"),
     ("                stride_K2, stride_V2, stride_mask, KQ_max, KQ_sum, FATTN_TILE_VKQ_ARGS, k_VKQ_0, k_VKQ_max, col_Q_0, head_bias, rows);\n        }\n    }\n","                stride_K2, stride_V2, stride_mask, KQ_max, KQ_sum, FATTN_TILE_VKQ_ARGS, k_VKQ_0, k_VKQ_max, col_Q_0, head_bias, rows);\n"+STEP+"        }\n    }\n"),
     ("            const float val = expf(sink - KQ_max[jc0]);\n            KQ_sum[jc0] = KQ_sum[jc0]*KQ_max_scale + val;\n","            const float val = expf(sink - KQ_max[jc0]);\n            KQ_sum[jc0] = KQ_sum[jc0]*KQ_max_scale + val;\n"),
     ("            __align__(16) float2 tmp[cpy_ne_D];\n#pragma unroll\n            for (int i1 = 0; i1 < cpy_ne_D; ++i1) {\n                tmp[i1] = __half22float2(VKQ[jc0*((DVp/2)/warp_size) + i0/warp_size + i1]);\n",
      "            __align__(16) float2 tmp[cpy_ne_D];\n#ifdef GGML_USE_HIP\n            __align__(16) float2 sum[cpy_ne_D] = {{0.0f, 0.0f}};\n            if constexpr (dst_sum) {\n                if (n_sums != 0) {\n                    ggml_cuda_memcpy_1<sizeof(sum)>(sum, &dst[j_dst_unrolled*DV + 2*i0 + threadIdx.x*(2*cpy_ne_D)]);\n                    const float scale_sum = expf(KQ_max_sum[jc0] - KQ_max[jc0]);\n#pragma unroll\n                    for (int i1 = 0; i1 < cpy_ne_D; ++i1) {\n                        sum[i1].x *= scale_sum;\n                        sum[i1].y *= scale_sum;\n                    }\n                }\n            }\n#endif // GGML_USE_HIP\n#pragma unroll\n            for (int i1 = 0; i1 < cpy_ne_D; ++i1) {\n                tmp[i1] = __half22float2(VKQ[jc0*((DVp/2)/warp_size) + i0/warp_size + i1]);\n#ifdef GGML_USE_HIP\n                if constexpr (dst_sum) {\n                    tmp[i1].x += sum[i1].x;\n                    tmp[i1].y += sum[i1].y;\n                }\n#endif // GGML_USE_HIP\n")]
