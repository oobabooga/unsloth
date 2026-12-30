// SPDX-License-Identifier: AGPL-3.0-only
// known DEVICE KV_LIST SCALES : flash attention with an answer known in FP64. K = 0, so the weight of a cell is exp(mask) for every query, and the output is sum(w*V)/sum(w).
// weights: flat (mask 0), spread (mask uniform in -4..0), recent (mask falls to -8 at the oldest cell). Values: a mean per dimension (uniform -1..1) plus noise of 0.5, times SCALE.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>
struct shape { int hs, nh, gqa, nb; ggml_type type; };
int main(int argc, char ** argv) {
    if (argc < 4) return 1;
    ggml_backend_load_all(); ggml_backend_t be = ggml_backend_init_by_name(argv[1], nullptr); if (!be) { printf("no device %s\n", argv[1]); return 2; }
    const shape S[] = { {64,4,4,512,GGML_TYPE_F16}, {128,4,4,512,GGML_TYPE_F16}, {128,4,4,512,GGML_TYPE_Q8_0}, {128,8,2,512,GGML_TYPE_F16}, {256,4,4,512,GGML_TYPE_F16}, {256,4,4,512,GGML_TYPE_Q8_0}, {256,2,8,512,GGML_TYPE_F16}, {192,2,16,512,GGML_TYPE_F16},
        {40,16,1,512,GGML_TYPE_F16}, {64,16,1,512,GGML_TYPE_F16}, {72,16,1,512,GGML_TYPE_F16}, {128,32,1,512,GGML_TYPE_F16}, {256,8,1,512,GGML_TYPE_F16}, {512,2,8,512,GGML_TYPE_F16}, {512,2,8,512,GGML_TYPE_Q8_0} };
    for (char * p = strtok(argv[2], ","); p; p = strtok(nullptr, ",")) for (const shape & s : S) for (int w = 0; w < 3; w++) {
        const int kv = atoi(p), dv = s.hs == 192 ? 128 : s.hs; std::mt19937 g(kv + s.hs + w); std::uniform_real_distribution<float> U(-1, 1); std::normal_distribution<float> N(0, 0.5f);
        std::vector<float> m(kv), base((size_t) dv*kv); std::vector<double> wt(kv); double sw = 0; std::vector<float> mean(dv); for (float & x : mean) x = U(g);
        for (int c = 0; c < kv; c++) { const float x = w == 0 ? 0 : w == 1 ? 2*U(g) - 2 : -8.0f*(kv - 1 - c)/kv; const ggml_fp16_t h = ggml_fp32_to_fp16(x); m[c] = ggml_fp16_to_fp32(h); wt[c] = std::exp((double) m[c]); sw += wt[c]; for (int d = 0; d < dv; d++) base[(size_t) c*dv + d] = mean[d] + N(g); }
        for (int a = 3; a < argc; a++) {
            const float scale = atof(argv[a]); std::vector<float> v(base.size()); for (size_t i = 0; i < v.size(); i++) v[i] = base[i]*scale;
            std::vector<uint8_t> vq(ggml_row_size(s.type, dv)*kv); ggml_quantize_chunk(s.type, v.data(), vq.data(), 0, kv, dv, nullptr);
            if (s.type == GGML_TYPE_F16) ggml_fp16_to_fp32_row((const ggml_fp16_t *) vq.data(), v.data(), v.size()); else ggml_get_type_traits(s.type)->to_float(vq.data(), v.data(), v.size());
            std::vector<double> want(dv, 0); for (int c = 0; c < kv; c++) for (int d = 0; d < dv; d++) want[d] += wt[c]*v[(size_t) c*dv + d]; for (double & x : want) x /= sw;
            ggml_init_params ip = { ggml_tensor_overhead()*16 + ggml_graph_overhead(), nullptr, true }; ggml_context * ctx = ggml_init(ip);
            ggml_tensor * Q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, s.hs, s.nb, s.nh*s.gqa), * K = ggml_new_tensor_3d(ctx, s.type, s.hs, kv, s.nh), * V = ggml_new_tensor_3d(ctx, s.type, dv, kv, s.nh), * M = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, kv, s.nb);
            ggml_tensor * out = ggml_flash_attn_ext(ctx, Q, K, V, M, 1.0f/std::sqrt((float) s.hs), 0.0f, 0.0f); ggml_prec_set_acc(out, GGML_PREC_F32); ggml_cgraph * gf = ggml_new_graph(ctx); ggml_build_forward_expand(gf, out);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be); if (!buf) { printf("no memory\n"); return 3; }
            { std::vector<float> q(ggml_nelements(Q)); for (float & x : q) x = U(g); ggml_backend_tensor_set(Q, q.data(), 0, ggml_nbytes(Q)); std::vector<uint8_t> z(ggml_nbytes(K), 0); ggml_backend_tensor_set(K, z.data(), 0, z.size());
              for (int h = 0; h < s.nh; h++) ggml_backend_tensor_set(V, vq.data(), h*vq.size(), vq.size()); std::vector<ggml_fp16_t> r(kv); ggml_fp32_to_fp16_row(m.data(), r.data(), kv); for (int i = 0; i < s.nb; i++) ggml_backend_tensor_set(M, r.data(), (size_t) i*kv*2, (size_t) kv*2); }
            const ggml_status st = ggml_backend_graph_compute(be, gf); std::vector<float> o(ggml_nelements(out)); ggml_backend_tensor_get(out, o.data(), 0, ggml_nbytes(out));
            double e = 0, n = 0, mx = 0; long bad = 0; for (size_t i = 0; i < o.size(); i++) { const double x = want[i % dv]; if (!std::isfinite(o[i])) { bad++; continue; } e += (o[i] - x)*(o[i] - x); n += x*x; mx = std::max(mx, std::fabs(o[i] - x)/scale); }
            printf("KNOWN hs %d gqa %d %s kv %d %s scale %g total %.0f | relative error %.3e worst place %.3e not finite %ld of %zu rc %d\n", s.hs, s.gqa, ggml_type_name(s.type), kv, w == 0 ? "flat" : w == 1 ? "spread" : "recent", scale, sw*scale/8, std::sqrt(e/std::max(n, 1e-30)), mx, bad, o.size(), (int) st); fflush(stdout);
            ggml_backend_buffer_free(buf); ggml_free(ctx);
        }
    }
    ggml_backend_free(be); printf("KNOWN DONE\n"); return 0;
}
