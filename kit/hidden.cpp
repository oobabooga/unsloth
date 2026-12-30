// SPDX-License-Identifier: AGPL-3.0-only
// hidden.cpp: row 1045. Do K/V cells that the mask hides change the result? Same Q, visible K/V and mask; only the content of the hidden cells changes. Public ggml API, links to a published package.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
static std::vector<float> run(ggml_backend_t be, int mode, int d, int n_q, int n_kv, int heads, int kvh, int seen, float hidden, bool rnd, ggml_type kvt, bool causal) {
    ggml_init_params ip = { 16*1024*1024, nullptr, true }; ggml_context * c = ggml_init(ip);
    ggml_tensor * out, * q = nullptr, * k, * v, * m = nullptr, * p = nullptr;
    v = ggml_new_tensor_4d(c, kvt, d, n_kv, kvh, 1); k = ggml_new_tensor_4d(c, kvt, d, n_kv, kvh, 1);
    if (mode == 0) { q = ggml_new_tensor_4d(c, GGML_TYPE_F32, d, n_q, heads, 1); m = ggml_new_tensor_4d(c, GGML_TYPE_F16, n_kv, n_q, 1, 1); out = ggml_flash_attn_ext(c, q, k, v, m, 1.0f/std::sqrt((float) d), 0.0f, 0.0f); }
    else { p = ggml_new_tensor_3d(c, GGML_TYPE_F32, n_kv, n_q, kvh); ggml_tensor * vt = ggml_new_tensor_3d(c, GGML_TYPE_F16, n_kv, d, kvh); v = vt; out = ggml_mul_mat(c, vt, p); }
    ggml_cgraph * g = ggml_new_graph(c); ggml_build_forward_expand(g, out); ggml_backend_buffer_t b = ggml_backend_alloc_ctx_tensors(c, be); if (!b) { printf("ALLOC FAILED\n"); exit(1); }
    if (!ggml_backend_supports_op(be, out)) { printf("NOT SUPPORTED\n"); exit(1); }
    std::mt19937 r(7), h(99); std::normal_distribution<float> n(0, 1);
    auto put = [&](ggml_tensor * t, const std::vector<float> & x) { std::vector<uint8_t> y(ggml_nbytes(t)); if (t->type == GGML_TYPE_F32) memcpy(y.data(), x.data(), y.size()); else if (t->type == GGML_TYPE_F16) ggml_fp32_to_fp16_row(x.data(), (ggml_fp16_t *) y.data(), x.size()); else ggml_quantize_chunk(t->type, x.data(), y.data(), 0, x.size()/t->ne[0], t->ne[0], nullptr); ggml_backend_tensor_set(t, y.data(), 0, y.size()); };
    auto hid = [&]() { float z = n(h); return rnd ? z*hidden : hidden; };
    if (mode == 0) {
        std::vector<float> Q((size_t) d*n_q*heads), K((size_t) d*n_kv*kvh), V(K.size()), M((size_t) n_kv*n_q);
        for (auto & x : Q) x = n(r)*3; for (int l = 0; l < kvh; l++) for (int j = 0; j < n_kv; j++) for (int i = 0; i < d; i++) { size_t at = ((size_t) l*n_kv + j)*d + i; float a = n(r)*2, e = n(r)*0.3f; K[at] = j < seen ? a : hid(); V[at] = j < seen ? e : hid(); }
        for (int j = 0; j < n_q; j++) for (int i = 0; i < n_kv; i++) M[(size_t) j*n_kv + i] = i < seen && (!causal || i <= seen - n_q + j) ? 0.0f : -INFINITY;
        put(q, Q); put(k, K); put(v, V); put(m, M);
    } else {
        std::vector<float> P((size_t) n_kv*n_q*kvh), V((size_t) n_kv*d*kvh);
        for (int l = 0; l < kvh; l++) for (int j = 0; j < n_q; j++) { double s = 0; float * x = &P[((size_t) l*n_q + j)*n_kv]; for (int i = 0; i < n_kv; i++) { float z = std::exp(n(r)*2); x[i] = i < seen ? z : 0.0f; s += x[i]; } for (int i = 0; i < n_kv; i++) x[i] /= (float) s; }
        for (int l = 0; l < kvh; l++) for (int j = 0; j < d; j++) for (int i = 0; i < n_kv; i++) { float e = n(r)*0.3f; V[((size_t) l*d + j)*n_kv + i] = i < seen ? e : hid(); }
        put(p, P); put(v, V);
    }
    if (ggml_backend_graph_compute(be, g) != GGML_STATUS_SUCCESS) { printf("COMPUTE FAILED\n"); exit(1); }
    std::vector<float> o(ggml_nelements(out)); ggml_backend_tensor_get(out, o.data(), 0, ggml_nbytes(out)); ggml_backend_buffer_free(b); ggml_free(c); return o;
}
int main() {
    ggml_backend_load_all();
    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i); if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_ACCEL) continue; ggml_backend_t be = ggml_backend_dev_init(dev, nullptr); printf("DEVICE %s | %s\n", ggml_backend_dev_name(dev), ggml_backend_dev_description(dev));
        const bool cpu = ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU;
        struct T { const char * name; int mode, d, nq, nkv, h, kvh, seen; ggml_type t; } ts[] = {
            { "attention d128 q384 f16", 0, 128, 384, 512, 16, 8, 401, GGML_TYPE_F16 }, { "attention d256 q384 f16", 0, 256, 384, 512, 8, 2, 401, GGML_TYPE_F16 }, { "attention d256 q1 f16", 0, 256, 1, 512, 8, 2, 401, GGML_TYPE_F16 },
            { "attention d128 q384 q8_0", 0, 128, 384, 512, 16, 8, 401, GGML_TYPE_Q8_0 }, { "attention d128 q384 f16 whole blocks hidden", 0, 128, 384, 512, 16, 8, 384, GGML_TYPE_F16 }, { "mul_mat P x V f16", 1, 128, 384, 512, 8, 8, 401, GGML_TYPE_F16 } };
        for (auto & t : ts) {
            auto f = [&](float h, bool rnd) { return run(be, t.mode, t.d, t.nq, t.nkv, t.h, t.kvh, t.seen, h, rnd, t.t, false); };
            auto ref = f(0, false);
            struct { const char * n; float h; bool rnd; } hs[] = { { "zero again", 0, false }, { "like visible 0.3", 0.3f, true }, { "random 3", 3, true }, { "random 100", 100, true }, { "constant 1000", 1000, false } };
            for (auto & x : hs) { auto o = f(x.h, x.rnd); size_t ne = 0; double mx = 0, s = 0, rs = 0; for (size_t j = 0; j < o.size(); j++) { ne += memcmp(&o[j], &ref[j], 4) != 0; double e = std::fabs((double) o[j] - ref[j]); mx = std::max(mx, e); s += e*e; rs += (double) ref[j]*ref[j]; }
                printf("HIDDEN %-10s %-46s hidden cells %-17s: %zu of %zu values differ, relative %.2e, largest %.2e%s\n", ggml_backend_dev_name(dev), t.name, x.n, ne, o.size(), std::sqrt(s/rs), mx, o[0] != o[0] ? " NaN" : ""); }
            if (cpu) fflush(stdout);
        }
        ggml_backend_free(be);
    }
}
