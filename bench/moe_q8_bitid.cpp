// moe_q8_bitid.cpp (o1 r171): bit-identity probe for GGML_VK_MOE_GATE_UP_Q8 (g15 r32 32a).
// Builds the routed-expert block exactly as build_moe_ffn does (broadcast input [K,1,n_tok], MUL_MAT_ID gate, MUL_MAT_ID up,
// GLU), optionally preceded by a dense mat-vec on the same activation (the shared-expert / router read that leaves the
// activation quantized in prealloc_y, so the reshape_3d reuse path of 32a runs), on a ggml backend, and prints one FNV-1a 64
// hash of the output bytes per case. Run it twice (switch unset, then =1) and diff the two outputs: every line must match.
// Deterministic inputs (fixed xorshift seeds), so the hash depends only on the kernels.
//
// usage: moe_q8_bitid [--backend Vulkan0|ROCm0|CPU] [--types q4_K,q8_0,...] [--quick]
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static uint64_t rs = 0x9E3779B97F4A7C15ull;
static inline uint64_t xr() { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return rs; }
static inline float fr() { return (float)((xr() >> 11) * (1.0 / 9007199254740992.0)) * 2.0f - 1.0f; }

static uint64_t fnv(const void * p, size_t n) {
    const uint8_t * b = (const uint8_t *) p;
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ull; }
    return h;
}

struct shape_t { int64_t K, M; ggml_glu_op glu; const char * name; };

int main(int argc, char ** argv) {
    std::string bname = "Vulkan0";
    std::vector<ggml_type> types = {GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0, GGML_TYPE_MXFP4, GGML_TYPE_IQ4_XS, GGML_TYPE_Q4_0};
    bool quick = false;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--backend") && i + 1 < argc) { bname = argv[++i]; }
        else if (!strcmp(argv[i], "--quick")) { quick = true; }
        else if (!strcmp(argv[i], "--types") && i + 1 < argc) {
            types.clear();
            std::string s = argv[++i];
            size_t p = 0;
            while (p <= s.size()) {
                size_t q = s.find(',', p); if (q == std::string::npos) q = s.size();
                std::string t = s.substr(p, q - p);
                for (int k = 0; k < GGML_TYPE_COUNT; ++k) {
                    const char * nm = ggml_type_name((ggml_type) k);
                    if (nm && t == nm) types.push_back((ggml_type) k);
                }
                p = q + 1;
            }
        }
    }
    ggml_backend_load_all();
    ggml_backend_dev_t dev = ggml_backend_dev_by_name(bname.c_str());
    if (!dev) { fprintf(stderr, "no backend device %s\n", bname.c_str()); return 3; }
    ggml_backend_t be = ggml_backend_dev_init(dev, nullptr);
    printf("device %s: %s\n", ggml_backend_dev_name(dev), ggml_backend_dev_description(dev));

    const shape_t shapes[] = {{2048, 512, GGML_GLU_OP_SWIGLU, "qwen4"}, {2816, 704, GGML_GLU_OP_GEGLU, "gemma4"}};
    const int n_expert = 16, n_used = 8, n_sh = 256;
    std::vector<int> ntoks = quick ? std::vector<int>{1, 4, 8, 9} : std::vector<int>{1, 2, 3, 4, 5, 8, 9};
    int n_cases = 0, n_nan = 0;
    for (ggml_type type : types) {
        for (const shape_t & sh : shapes) {
            if (sh.K % ggml_blck_size(type) != 0) continue;
            // weights: gate, up [K, M, n_expert], dense [K, n_sh]
            ggml_init_params wp = {3 * ggml_tensor_overhead(), nullptr, true};
            ggml_context * wctx = ggml_init(wp);
            ggml_tensor * wg = ggml_new_tensor_3d(wctx, type, sh.K, sh.M, n_expert);
            ggml_tensor * wu = ggml_new_tensor_3d(wctx, type, sh.K, sh.M, n_expert);
            ggml_tensor * wd = ggml_new_tensor_2d(wctx, type, sh.K, n_sh);
            ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, be);
            rs = 0x1234567ull + (uint64_t) type * 7919 + (uint64_t) sh.K;
            ggml_quantize_init(type);
            for (ggml_tensor * w : {wg, wu, wd}) {
                const int64_t nrows = ggml_nrows(w);
                std::vector<float> f((size_t) (nrows * sh.K));
                for (auto & v : f) v = fr() * 0.05f;
                std::vector<uint8_t> q(ggml_nbytes(w));
                ggml_quantize_chunk(type, f.data(), q.data(), 0, nrows, sh.K, nullptr);
                ggml_backend_tensor_set(w, q.data(), 0, q.size());
            }
            for (int nt : ntoks) {
                for (int reuse = 0; reuse <= 1; ++reuse) {
                    ggml_init_params cp = {64 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true};
                    ggml_context * ctx = ggml_init(cp);
                    ggml_tensor * x = nullptr, * cur, * dense = nullptr;
                    if (reuse) {
                        x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, sh.K, nt);
                        ggml_set_input(x);
                        dense = ggml_mul_mat(ctx, wd, x);
                        ggml_set_output(dense);
                        cur = ggml_reshape_3d(ctx, x, sh.K, 1, nt);
                    } else {
                        cur = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, sh.K, 1, nt);
                        ggml_set_input(cur);
                    }
                    ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, nt);
                    ggml_set_input(ids);
                    ggml_tensor * g = ggml_mul_mat_id(ctx, wg, cur, ids);
                    ggml_tensor * u = ggml_mul_mat_id(ctx, wu, cur, ids);
                    ggml_tensor * out = ggml_glu_split(ctx, g, u, sh.glu);
                    ggml_set_output(out);
                    ggml_cgraph * gf = ggml_new_graph(ctx);
                    if (dense) ggml_build_forward_expand(gf, dense);
                    ggml_build_forward_expand(gf, out);
                    ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be));
                    if (!ggml_gallocr_alloc_graph(ga, gf)) { fprintf(stderr, "alloc failed\n"); return 4; }
                    rs = 0xABCDEFull + (uint64_t) nt * 131 + (uint64_t) sh.K;
                    std::vector<float> xin((size_t) (sh.K * nt));
                    for (auto & v : xin) v = fr();
                    ggml_backend_tensor_set(reuse ? x : cur, xin.data(), 0, xin.size() * sizeof(float));
                    std::vector<int32_t> idv((size_t) (n_used * nt));
                    for (int t = 0; t < nt; ++t) {
                        int perm[n_expert];
                        for (int e = 0; e < n_expert; ++e) perm[e] = e;
                        for (int e = n_expert - 1; e > 0; --e) { int j = (int) (xr() % (uint64_t) (e + 1)); int tmp = perm[e]; perm[e] = perm[j]; perm[j] = tmp; }
                        for (int s = 0; s < n_used; ++s) idv[(size_t) (t * n_used + s)] = perm[s];
                    }
                    ggml_backend_tensor_set(ids, idv.data(), 0, idv.size() * sizeof(int32_t));
                    if (ggml_backend_graph_compute(be, gf) != GGML_STATUS_SUCCESS) { fprintf(stderr, "compute failed\n"); return 5; }
                    std::vector<float> o((size_t) ggml_nelements(out));
                    ggml_backend_tensor_get(out, o.data(), 0, o.size() * sizeof(float));
                    if (const char * dd = getenv("O1R171_DUMP")) {
                        char fn[512];
                        snprintf(fn, sizeof(fn), "%s/%s_%s_%d_%d.f32", dd, ggml_type_name(type), sh.name, nt, reuse);
                        if (FILE * fo = fopen(fn, "wb")) { fwrite(o.data(), sizeof(float), o.size(), fo); fclose(fo); }
                    }
                    int nan = 0; double sa = 0;
                    for (float v : o) { if (!std::isfinite(v)) nan++; sa += std::fabs(v); }
                    uint64_t hd = 0;
                    if (dense) {
                        std::vector<float> d((size_t) ggml_nelements(dense));
                        ggml_backend_tensor_get(dense, d.data(), 0, d.size() * sizeof(float));
                        hd = fnv(d.data(), d.size() * sizeof(float));
                    }
                    printf("case type=%s shape=%s K=%" PRId64 " M=%" PRId64 " n_tok=%d reuse=%d hash=%016" PRIx64 " dense=%016" PRIx64 " nonfinite=%d mean_abs=%.6e\n",
                           ggml_type_name(type), sh.name, sh.K, sh.M, nt, reuse, fnv(o.data(), o.size() * sizeof(float)), hd, nan, sa / (double) o.size());
                    fflush(stdout);
                    n_cases++; n_nan += nan;
                    ggml_gallocr_free(ga);
                    ggml_free(ctx);
                }
            }
            ggml_backend_buffer_free(wbuf);
            ggml_free(wctx);
        }
    }
    printf("done cases=%d nonfinite=%d\n", n_cases, n_nan);
    ggml_backend_free(be);
    return n_nan ? 6 : 0;
}
