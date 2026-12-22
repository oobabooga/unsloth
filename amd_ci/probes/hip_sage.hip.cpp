// From leejet/stable-diffusion.cpp f5917dd27b (MIT license, (c) 2023 leejet), changed: bf16 inputs and output.
template <bool B, class X, class Y> struct cond_ { using t = X; };
template <class X, class Y> struct cond_<false, X, Y> { using t = Y; };
template <bool B, class X, class Y> using cond_t = typename cond_<B, X, Y>::t;
using int8_t = signed char; using uint8_t = unsigned char;
#ifndef INFINITY
#define INFINITY __builtin_inff()
#endif
#ifndef __SD_CORE_CUDA_SAGEATTENTION_HIP_WMMA_CUH__
#define __SD_CORE_CUDA_SAGEATTENTION_HIP_WMMA_CUH__



#if (defined(__gfx1200__) || defined(__gfx1201__)) && __has_builtin(__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12) && __has_builtin(__builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12)
#define SD_HIP_SAGE_RDNA4
#if __has_builtin(__builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12) && __has_builtin(__builtin_amdgcn_cvt_pk_fp8_f32)
#define SD_HIP_SAGE_FP8
#endif
#elif __has_builtin(__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32) && __has_builtin(__builtin_amdgcn_wmma_f32_16x16x16_f16_w32)
#define SD_HIP_SAGE_RDNA3
#endif

namespace sd_hip::sage {
    
    // bf16 is the top half of an fp32: convert by shifting, never by reading it as fp16
    static __device__ __forceinline__ float bf(unsigned short x) { return __builtin_bit_cast(float, unsigned(x) << 16); }
    static __device__ __forceinline__ unsigned short tobf(float x) {
        const unsigned u = __builtin_bit_cast(unsigned, x);
        return (unsigned short)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
    }
    enum class Kernel {
        FP16,
        FP8,
        INT8,
    };

    using Float8 = float __attribute__((ext_vector_type(8)));
    using Int8   = int __attribute__((ext_vector_type(8)));

    // RDNA3 repeats the entire input in both half-waves and distributes even/odd
    // accumulator rows. RDNA4 splits both operands and results into contiguous halves.
#ifdef SD_HIP_SAGE_RDNA3
    static constexpr bool replicate = true;
#else
    static constexpr bool replicate = false;
#endif
    static constexpr int elements = replicate ? 16 : 8;
    using Bytes                   = int __attribute__((ext_vector_type(elements / 4)));
    using Halves                  = _Float16 __attribute__((ext_vector_type(elements)));

    template <bool Signed>
    static __device__ __forceinline__ Int8 mul_i8(Bytes a, Bytes b, Int8 acc) {
#if defined(SD_HIP_SAGE_RDNA4)
        return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, Signed, b, acc, false);
#elif defined(SD_HIP_SAGE_RDNA3)
        return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, Signed, b, acc, false);
#else
        __builtin_trap();
#endif
    }

    static __device__ __forceinline__ int acc_index(int i) {
        const int group = (threadIdx.x / 16) % 2;
        return replicate ? 2 * i + group : 8 * group + i;
    }

    template <typename T>
    static __device__ __forceinline__ T pack_probabilities(Float8 p) {
        T result;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            if constexpr (replicate) {
                const float peer  = __shfl_xor(p[i], 16, 32);
                result[2 * i]     = threadIdx.x & 16 ? peer : p[i];
                result[2 * i + 1] = threadIdx.x & 16 ? p[i] : peer;
            } else {
                result[i] = p[i];
            }
        }
        return result;
    }
}

#endif

#ifndef SD_HIP_SAGE_FP8
#error no FP8 WMMA builtins for this target
#endif
#ifndef __SD_CORE_CUDA_SAGEATTENTION_HIP_ATTN_FP16_CUH__
#define __SD_CORE_CUDA_SAGEATTENTION_HIP_ATTN_FP16_CUH__



namespace sd_hip::sage {
    static __device__ __forceinline__ Float8 mul_fp16(Halves v, Halves p, Float8 acc) {
#if defined(SD_HIP_SAGE_RDNA4)
        return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(v, p, acc);
#elif defined(SD_HIP_SAGE_RDNA3)
        return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(v, p, acc);
#else
        __builtin_trap();
#endif
    }
}

#endif
#ifndef __SD_CORE_CUDA_SAGEATTENTION_HIP_ATTN_FP8_CUH__
#define __SD_CORE_CUDA_SAGEATTENTION_HIP_ATTN_FP8_CUH__



namespace sd_hip::sage {
    static __device__ __forceinline__ Bytes pack_fp8(Float8 x) {
#ifdef SD_HIP_SAGE_FP8
        Bytes result;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int lo = __builtin_amdgcn_cvt_pk_fp8_f32(x[4 * i], x[4 * i + 1], 0, false);
            result[i]    = __builtin_amdgcn_cvt_pk_fp8_f32(x[4 * i + 2], x[4 * i + 3], lo, true);
        }
        return result;
#else
        __builtin_trap();
#endif
    }

    static __device__ __forceinline__ Float8 mul_fp8(Bytes v, Bytes p, Float8 acc) {
#ifdef SD_HIP_SAGE_FP8
        return __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(v, p, acc);
#else
        __builtin_trap();
#endif
    }
}

#endif
#ifndef __SD_CORE_CUDA_HIP_SAGE_KERNELS_CUH__
#define __SD_CORE_CUDA_HIP_SAGE_KERNELS_CUH__







namespace sd_hip::sage {
    struct Input {
        const void* data;
        size_t token, head, batch;
        bool f16;

        __device__ size_t offset(int plane, int heads, int row, int channel) const {
            return (plane / heads) * batch + (plane % heads) * head + row * token + channel;
        }

        __device__ float load(int plane, int heads, int row, int channel) const {
            const size_t index = offset(plane, heads, row, channel);
            return bf(static_cast<const unsigned short*>(data)[index]);
        }
    };

    struct Problem {
        Input q, k, v;
        unsigned short* out;
        int dim, lq, lk, hq, hk, batch;
        float scale, v_scale;
    };

    struct Workspace {
        int8_t *q, *k;
        void* v;
        float *q_scale, *k_scale, *k_mean, *v_scale, *v_mean;
        size_t size;

    };

    static constexpr int chunk_size = 512;

    template <Kernel Mode>
    static __device__ void store_stats(Workspace w, int dst, int length, bool key, float sum, float lo, float hi) {
        const float mean = sum / length;
        if (key) {
            w.k_mean[dst] = mean;
        } else if constexpr (Mode == Kernel::INT8) {
            w.v_mean[dst]  = mean;
            w.v_scale[dst] = fmaxf(1e-12f, fmaxf(hi - mean, mean - lo)) / 127.f;
        } else {
            w.v_scale[dst] = fmaxf(1e-12f, fmaxf(hi, -lo)) / 448.f;
        }
    }

    template <int D, Kernel Mode>
    static __global__ void channel_stats(Problem p, Workspace w, int first = 0) {
        const int plane = blockIdx.y;
        const int chunk = blockIdx.x / (D / 32);
        const int c     = blockIdx.x % (D / 32) * 32 + threadIdx.x % 32;
        const int dst   = plane * D + c;
        const bool key  = blockIdx.z == 0;
        float sum = 0.f, lo = INFINITY, hi = -INFINITY;
        if (c < p.dim) {
            const Input input = key ? p.k : p.v;
            const int end     = min(p.lk, (chunk + 1) * chunk_size);
#pragma unroll 4
            for (int i = chunk * chunk_size + threadIdx.x / 32; i < end; i += 8) {
                const float x = input.load(first + plane, p.hk, i, c);
                sum += x;
                lo = fminf(lo, x);
                hi = fmaxf(hi, x);
            }
        } else {
            lo = hi = 0.f;
        }
        __shared__ float partial[3][256];
        const int tid   = threadIdx.x;
        partial[0][tid] = sum;
        partial[1][tid] = lo;
        partial[2][tid] = hi;
#pragma unroll
        for (int step = 128; step >= 32; step /= 2) {
            __syncthreads();
            if (tid < step) {
                partial[0][tid] += partial[0][tid + step];
                partial[1][tid] = fminf(partial[1][tid], partial[1][tid + step]);
                partial[2][tid] = fmaxf(partial[2][tid], partial[2][tid + step]);
            }
        }
        if (tid < 32) {
            if (p.lk <= chunk_size) {
                store_stats<Mode>(w, dst, p.lk, key, partial[0][tid], partial[1][tid], partial[2][tid]);
            } else {
                // Before packing K, its buffer has room for four FP32 statistics
                // per channel per chunk, including a partial final chunk.
                const int index = (plane * (gridDim.x / (D / 32)) + chunk) * 4 * D + c;
                auto* scratch   = reinterpret_cast<float*>(w.k) + index;
                if (key) {
                    scratch[0] = partial[0][tid];
                } else {
                    scratch[D]     = partial[0][tid];
                    scratch[2 * D] = partial[1][tid];
                    scratch[3 * D] = partial[2][tid];
                }
            }
        }
    }

    template <int D, Kernel Mode>
    static __global__ void reduce_stats(Problem p, Workspace w, int chunks) {
        const int dst = blockIdx.x * D + threadIdx.x;
        float k_sum = 0.f, v_sum = 0.f, lo = INFINITY, hi = -INFINITY;
        for (int i = 0; i < chunks; ++i) {
            const auto* scratch = reinterpret_cast<const float*>(w.k) + (blockIdx.x * chunks + i) * 4 * D + threadIdx.x;
            k_sum += scratch[0];
            if constexpr (Mode != Kernel::FP16) {
                v_sum += scratch[D];
                lo = fminf(lo, scratch[2 * D]);
                hi = fmaxf(hi, scratch[3 * D]);
            }
        }
        store_stats<Mode>(w, dst, p.lk, true, k_sum, 0.f, 0.f);
        if constexpr (Mode != Kernel::FP16)
            store_stats<Mode>(w, dst, p.lk, false, v_sum, lo, hi);
    }

    template <int D, bool Key>
    static __global__ void quantize_rows(Problem p, Workspace w, int padded, int first = 0) {
        constexpr int width = D / 8;
        const int plane     = blockIdx.y;
        const int lane      = threadIdx.x % width;
        const int row       = blockIdx.x * (256 / width) + threadIdx.x / width;
        if (row >= padded)
            return;
        const int c       = lane * 8;
        const auto& input = Key ? p.k : p.q;
        const int heads   = Key ? p.hk : p.hq;
        Float8 x          = {};
        if (row < (Key ? p.lk : p.lq)) {
            const size_t offset = input.offset(first + plane, heads, row, c);
            if (c + 8 <= p.dim) {
                using Short8 = unsigned short __attribute__((ext_vector_type(8)));
                using UInt8  = unsigned __attribute__((ext_vector_type(8)));
                Short8 h;
                __builtin_memcpy(&h, static_cast<const unsigned short*>(input.data) + offset, sizeof(h));
                x = __builtin_bit_cast(Float8, UInt8(__builtin_convertvector(h, UInt8) << 16));
                if constexpr (Key)
                    x -= *reinterpret_cast<const Float8*>(w.k_mean + plane * D + c);
            } else {
#pragma unroll
                for (int i = 0; i < 8; ++i)
                    if (c + i < p.dim)
                        x[i] = input.load(first + plane, heads, row, c + i) - (Key ? w.k_mean[plane * D + c + i] : 0.f);
            }
        }
        float peak = 1e-12f;
#pragma unroll
        for (int i = 0; i < 8; ++i)
            peak = fmaxf(peak, fabsf(x[i]));
#pragma unroll
        for (int step = width / 2; step > 0; step /= 2)
            peak = fmaxf(peak, __shfl_xor(peak, step, width));
        const int index = plane * padded + row;
        if (lane == 0)
            (Key ? w.k_scale : w.q_scale)[index] = peak / 127.f;

        using Packed = int8_t __attribute__((ext_vector_type(8)));
        Packed bytes;
#pragma unroll
        for (int i = 0; i < 8; ++i)
            bytes[i] = int8_t(rintf(x[i] * (127.f / peak)));
        // Each 16x16 operand occupies a contiguous tile in the WMMA load order.
        const int offset = (index / 16) * (16 * D) + (c / 16) * 256 + (row % 16) * 16 + c % 16;

        *reinterpret_cast<Packed*>((Key ? w.k : w.q) + offset) = bytes;
    }

    template <int D, Kernel Mode>
    static __global__ void transpose_values(Problem p, Workspace w, int padded) {
        const int plane   = blockIdx.y;
        const int row     = blockIdx.x / (D / 32) * 16;
        const int c       = blockIdx.x % (D / 32) * 32 + threadIdx.x % 32;
        const int y       = threadIdx.x / 32;
        const int channel = plane * D + c;
        const int offset  = (plane * padded + row) * D + c * 16 + y * 8;
        Float8 x;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int token = row + y * 8 + i;
            float value     = token < p.lk && c < p.dim ? p.v.load(plane, p.hk, token, c) : 0.f;
            if constexpr (Mode == Kernel::FP16)
                value *= p.v_scale;
            else if constexpr (Mode == Kernel::INT8)
                value = token < p.lk ? rintf((value - w.v_mean[channel]) / w.v_scale[channel]) : 0.f;
            else
                value /= w.v_scale[channel];
            x[i] = value;
        }
        if constexpr (Mode == Kernel::FP8) {
            *reinterpret_cast<Bytes*>(static_cast<int8_t*>(w.v) + offset) = pack_fp8(x);
        } else {
            using Value = cond_t<Mode == Kernel::FP16, _Float16, int8_t>;
            using Pack  = Value __attribute__((ext_vector_type(8)));

            *reinterpret_cast<Pack*>(static_cast<Value*>(w.v) + offset) = __builtin_convertvector(x, Pack);
        }
    }

    static __device__ __forceinline__ float fast_exp2(float x) {
#if __has_builtin(__builtin_amdgcn_exp2f)
        return __builtin_amdgcn_exp2f(x);
#else
        return exp2f(x);
#endif
    }

    template <int D, Kernel Mode>
    static __global__ __launch_bounds__(128) void attention(Problem p, Workspace w, int nq, int nk) {
        // FP16 V fragments take twice as many registers as packed FP8/INT8.
        constexpr int tiles     = Mode == Kernel::FP16 && D == 128 ? 2 : 4;
        constexpr bool wide_fp8 = Mode == Kernel::FP8 && D == 128;
        const int plane         = blockIdx.y;
        const int kv            = plane / (p.hq / p.hk);
        const int lane          = threadIdx.x % 16;
        const int offset        = lane * 16 + (replicate ? 0 : (threadIdx.x / 16 % 2) * 8);
        const int row           = (blockIdx.x * 4 + threadIdx.x / 32) * 16 + lane;
        // All lanes participate in WMMA for a partially filled query tile.
        if (row / 16 >= nq / 16)
            return;
        const int query       = plane * nq + row;
        constexpr float log2e = 1.44269504089f;
        const float q_scale   = w.q_scale[query] * (p.scale * log2e);
        Bytes q[D / 16];
        Float8 out[D / 16] = {};
#pragma unroll
        for (int d = 0; d < D / 16; ++d)
            q[d] = *reinterpret_cast<const Bytes*>(w.q + (query / 16) * (16 * D) + d * 256 + offset);

        float maximum = -INFINITY;
        float sum     = 0.f;
        for (int base = 0; base < p.lk; base += tiles * 16) {
            // Widen once so each unrolled tile uses a constant byte offset.
            const cond_t<wide_fp8, size_t, int> key = kv * nk + base;
            Float8 scores[tiles];
            float peak = -INFINITY;
#pragma unroll
            for (int t = 0; t < tiles; ++t) {
                Float8 scales;
                if constexpr (replicate) {
#pragma unroll
                    for (int i = 0; i < 8; ++i)
                        scales[i] = w.k_scale[key + 16 * t + acc_index(i)];
                } else {
                    scales = *reinterpret_cast<const Float8*>(w.k_scale + key + 16 * t + acc_index(0));
                }
                Int8 dot = {};
#pragma unroll
                for (int d = 0; d < D / 16; ++d) {
                    const auto k = *reinterpret_cast<const Bytes*>(w.k + size_t(key + 16 * t) * D + d * 256 + offset);
                    dot          = mul_i8<true>(k, q[d], dot);
                }
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    scores[t][i] = float(dot[i]) * scales[i];
                }
            }
            if (base + tiles * 16 > p.lk) {
#pragma unroll
                for (int t = 0; t < tiles; ++t)
#pragma unroll
                    for (int i = 0; i < 8; ++i)
                        if (base + t * 16 + acc_index(i) >= p.lk)
                            scores[t][i] = -INFINITY;
            }
#pragma unroll
            for (int t = 0; t < tiles; ++t)
#pragma unroll
                for (int i = 0; i < 8; ++i)
                    peak = fmaxf(peak, scores[t][i]);
            // A positive query scale preserves the maximum. Fold it into the
            // exponent's FMA, shifting the FP8 probabilities into range.
            constexpr float shift = Mode == Kernel::FP8 ? 8.f : 0.f;
            peak                  = fmaf(peak, q_scale, -shift);
            peak                  = fmaxf(peak, __shfl_xor(peak, 16, 32));
            const float next_max  = fmaxf(maximum, peak);
            const float rescale   = fast_exp2(maximum - next_max);
            maximum               = next_max;
            // INT8 uses a local maximum so a large earlier logit cannot round
            // the entire current tile to zero.
            const float origin = Mode == Kernel::INT8 ? peak : maximum;
            const float weight = Mode == Kernel::INT8 ? fast_exp2(peak - maximum) : 1.f;
            float tile_sum     = 0.f;
            using Fragment     = cond_t<Mode == Kernel::FP16, Halves, Bytes>;
            Fragment prob[tiles];
#pragma unroll
            for (int t = 0; t < tiles; ++t) {
                Float8 values;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float x = fast_exp2(fmaf(scores[t][i], q_scale, -origin));
                    if constexpr (Mode == Kernel::INT8)
                        x = fminf(255.f, rintf(x * 255.f));
                    tile_sum += x;
                    values[i] = x;
                }
                if constexpr (Mode == Kernel::FP16) {
                    prob[t] = pack_probabilities<Halves>(values);
                } else if constexpr (Mode == Kernel::FP8) {
                    prob[t] = pack_fp8(values);
                } else {
                    using U8 = uint8_t __attribute__((ext_vector_type(elements)));
                    prob[t]  = __builtin_bit_cast(Bytes, pack_probabilities<U8>(values));
                }
            }
            sum = sum * rescale + tile_sum * weight;
            if constexpr (wide_fp8) {
                // On long sequences most tiles leave the running maximum unchanged.
                if (rescale != 1.f) {
#pragma unroll
                    for (int d = 0; d < D / 16; ++d)
                        out[d] *= rescale;
                }
            }
#pragma unroll
            for (int d = 0; d < D / 16; ++d) {
                if constexpr (!wide_fp8)
                    out[d] *= rescale;
                Int8 dot = {};
#pragma unroll
                for (int t = 0; t < tiles; ++t) {
                    const auto v = static_cast<const Fragment*>(w.v)[size_t(key + t * 16) * (D / elements) + d * (256 / elements) + offset / elements];
                    if constexpr (Mode == Kernel::FP16)
                        out[d] = mul_fp16(v, prob[t], out[d]);
                    else if constexpr (Mode == Kernel::FP8)
                        out[d] = mul_fp8(v, prob[t], out[d]);
                    else
                        dot = mul_i8<false>(v, prob[t], dot);
                }
                if constexpr (Mode == Kernel::INT8)
                    out[d] += __builtin_convertvector(dot, Float8) * weight;
            }
        }
        // Both half-waves use the same running maximum, so merge their sums only once.
        sum += __shfl_xor(sum, 16, 32);
        if (row < p.lq) {
            const int dst   = ((plane / p.hq * p.lq + row) * p.hq + plane % p.hq) * p.dim;
            const float inv = 1.f / (Mode == Kernel::FP16 ? sum * p.v_scale : sum);
            if constexpr (wide_fp8) {
                if (p.dim == D) {
#pragma unroll
                    for (int d = 0; d < D / 16; ++d) {
                        const int c       = d * 16 + acc_index(0);
                        const auto scales = *reinterpret_cast<const Float8*>(w.v_scale + kv * D + c);
                        const Float8 x    = out[d] * inv * scales;
                        for (int i = 0; i < 8; ++i) p.out[dst + c + i] = tobf(x[i]);
                    }
                    return;
                }
            }
#pragma unroll
            for (int d = 0; d < D / 16; ++d) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int c = d * 16 + acc_index(i);
                    if (c < p.dim) {
                        float x = out[d][i] * inv;
                        if constexpr (Mode != Kernel::FP16)
                            x *= w.v_scale[kv * D + c];
                        if constexpr (Mode == Kernel::INT8)
                            x += w.v_mean[kv * D + c];
                        p.out[dst + c] = tobf(x);
                    }
                }
            }
        }
    }

    // Retain a full column of V across the block until its FP8 scale is known.
    // A lane holds groups of eight tokens in the order consumed by WMMA.
    template <int Channels, int Threads, int Packs>
    static __global__ __launch_bounds__(Threads) void quantize_fp8_values(Problem p, Workspace w, int padded) {
        const int plane      = blockIdx.y;
        const int tid        = threadIdx.x;
        const int c          = blockIdx.x * Channels + tid % Channels;
        const int row        = tid / Channels * 8;
        constexpr int stride = Threads / Channels * 8;
        const auto* in       = static_cast<const unsigned short*>(p.v.data) + p.v.offset(plane, p.hk, 0, c);
        Float8 values[Packs];
        float peak = 1e-12f;
#pragma unroll
        for (int j = 0; j < Packs; ++j) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int token = row + j * stride + i;
                const float x   = token < p.lk ? bf(in[token * p.v.token]) : 0.f;
                values[j][i]    = x;
                peak            = fmaxf(peak, fabsf(x));
            }
        }
        __shared__ float partial[Threads];
        partial[tid] = peak;
#pragma unroll
        for (int s = Threads / 2; s >= Channels; s /= 2) {
            __syncthreads();
            if (tid < s)
                partial[tid] = fmaxf(partial[tid], partial[tid + s]);
        }
        __syncthreads();
        const float scale = partial[tid % Channels] / 448.f;
        if (tid < Channels)
            w.v_scale[plane * p.dim + c] = scale;
#pragma unroll
        for (int j = 0; j < Packs; ++j) {
            const int token = row + j * stride;
            if (token < padded) {
                const int offset                                              = (plane * padded + token / 16 * 16) * p.dim + c * 16 + token % 16;
                *reinterpret_cast<Bytes*>(static_cast<int8_t*>(w.v) + offset) = pack_fp8(values[j] / scale);
            }
        }
    }

}
#endif




namespace sd_hip::sage {
    using RotaryRow = float __attribute__((ext_vector_type(4)));
    struct RotaryInput {
        Input x;
        const unsigned short *weight, *cs, *sn;
        float eps;
        int half_dim;
    };

    // Match the reduction used by the fast-math HIP RMSNorm + RoPE kernel on
    // gfx12. Its last XOR step sums the four local terms before the peer terms.
    // Reordering them can move a quantized value across a rounding boundary.
    static __device__ __forceinline__ RotaryRow rotate_row(RotaryInput in, int plane, int heads, int token) {
        const int lane  = threadIdx.x % 32;
        const auto* src = static_cast<const unsigned short*>(in.x.data) + in.x.offset(plane, heads, token, 0);
        RotaryRow part, x;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            x[j]      = bf(src[j * 32 + lane]);
            float sum = __fmul_rn(x[j], x[j]);
#pragma unroll
            for (int shift = 16; shift > 1; shift /= 2)
                sum = __fadd_rn(sum, __shfl_xor(sum, shift, 32));
            part[j] = sum;
        }
        float norm = (part[0] + part[1]) + (part[2] + part[3]);
        norm += __shfl_xor(part[0], 1, 32);
        norm += __shfl_xor(part[2], 1, 32) + __shfl_xor(part[1], 1, 32);
        norm += __shfl_xor(part[3], 1, 32);
        const float scale = rsqrtf(norm / 128.f + in.eps);
        RotaryRow y;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int c   = j * 32 + lane;
            const float v = __fmul_rn(__fmul_rn(scale, x[j]), bf(in.weight[c]));
            y[j]          = v;
            if (c < 2 * in.half_dim) {
                const bool low    = c < in.half_dim;
                const int partner = low ? c + in.half_dim : c - in.half_dim;
                const float r     = __fmul_rn(__fmul_rn(scale, bf(src[partner])), bf(in.weight[partner]));
                const float cc = bf(in.cs[token * 2 * in.half_dim + c]), ss = bf(in.sn[token * 2 * in.half_dim + c]);
                y[j]              = low ? __fsub_rn(__fmul_rn(v, cc), __fmul_rn(r, ss)) : __fadd_rn(__fmul_rn(r, ss), __fmul_rn(v, cc));
            }
        }
        return y;
    }

    template <bool Key>
    static __global__ void rotary_quantize(RotaryInput in, Workspace w, int heads, int length, int padded) {
        // Visit adjacent heads first so the waves reuse the same QKV pages.
        const int plane = blockIdx.x;
        const int lane  = threadIdx.x % 32;
        const int token = blockIdx.y * 8 + threadIdx.x / 32;
        RotaryRow a     = {};
        if (token < length)
            a = rotate_row(in, plane, heads, token);
        float peak = 1e-12f;
#pragma unroll
        for (int i = 0; i < 4; i++) {
            if constexpr (Key) {
                if (token < length)
                    a[i] -= w.k_mean[plane * 128 + i * 32 + lane];
            }
            peak = fmaxf(peak, fabsf(a[i]));
        }
#pragma unroll
        for (int shift = 16; shift > 0; shift /= 2)
            peak = fmaxf(peak, __shfl_xor(peak, shift, 32));
        const int index = plane * padded + token;
        if (lane == 0)
            (Key ? w.k_scale : w.q_scale)[index] = peak / 127.f;
        const int offset = index / 16 * 2048 + lane / 16 * 256 + token % 16 * 16 + lane % 16;
#pragma unroll
        for (int i = 0; i < 4; i++)
            (Key ? w.k : w.q)[offset + i * 512] = int8_t(rintf(a[i] * (127.f / peak)));
    }

    // Each wave visits one residue modulo eight in the original 512-token reduction.
    static __global__ void rotary_key_stats(RotaryInput in, Workspace w, int heads, int length) {
        const int plane = blockIdx.y;
        const int lane = threadIdx.x % 32, wave = threadIdx.x / 32;
        RotaryRow sum = {};
        const int end = min(length, int(blockIdx.x + 1) * chunk_size);
        for (int t = blockIdx.x * chunk_size + wave; t < end; t += 8) {
            sum += rotate_row(in, plane, heads, t);
        }
        __shared__ float partial[8][128];
#pragma unroll
        for (int j = 0; j < 4; ++j)
            partial[wave][lane + j * 32] = sum[j];
        __syncthreads();
        const int c = threadIdx.x;
        if (c < 128) {
            const float a                                                             = (partial[0][c] + partial[4][c]) + (partial[2][c] + partial[6][c]);
            const float b                                                             = (partial[1][c] + partial[5][c]) + (partial[3][c] + partial[7][c]);
            reinterpret_cast<float*>(w.k)[(plane * gridDim.x + blockIdx.x) * 512 + c] = a + b;
        }
    }

}
