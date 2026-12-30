// SPDX-License-Identifier: AGPL-3.0-only
// step.cpp: row 1045. One attention step of Qwen4's shape (16 heads, 2 K/V heads, 256, a prompt with a picture): all cells with a mask (ours while every block fits) against lists of visible cells per 8 tokens (ggml-org).
// Error of each against fp64 on the same fp16 K/V; the hidden cells hold zeros, positive or negative leftovers.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
static const int d = 256, H = 16, KH = 2; typedef std::vector<float> V;
static void put(ggml_tensor * t, const V & x) { if (t->type == GGML_TYPE_F16) { std::vector<ggml_fp16_t> y(x.size()); ggml_fp32_to_fp16_row(x.data(), y.data(), x.size()); ggml_backend_tensor_set(t, y.data(), 0, y.size()*2); } else ggml_backend_tensor_set(t, x.data(), 0, x.size()*4); }
static V run(ggml_backend_t be, bool lists, int nq, int nkv, int past, const V & Q, const V & K, const V & W) {
    ggml_init_params ip = { 16*1024*1024, nullptr, true }; ggml_context * c = ggml_init(ip); const int G = lists ? 8 : nq, S = lists ? (nq + 7)/8 : 1; V M, Qp((size_t) d*G*H*S, 0.0f); std::vector<int32_t> R;
    ggml_tensor * q = ggml_new_tensor_4d(c, GGML_TYPE_F32, d, G, H, S), * k = ggml_new_tensor_4d(c, GGML_TYPE_F16, d, nkv, KH, 1), * v = ggml_new_tensor_4d(c, GGML_TYPE_F16, d, nkv, KH, 1), * r = nullptr, * m, * o; int nl = nkv;
    for (int h = 0; h < H; h++) for (int j = 0; j < nq; j++) memcpy(&Qp[((((size_t) (j/G)*H + h)*G) + j%G)*d], &Q[((size_t) h*nq + j)*d], d*4);
    if (lists) { nl = (past + nq + 255)/256*256; r = ggml_new_tensor_2d(c, GGML_TYPE_I32, nl, S); R.assign((size_t) nl*S, -1); for (int s = 0; s < S; s++) for (int i = 0; i < past + std::min(nq, (s + 1)*8) ; i++) R[(size_t) s*nl + i] = i; }
    m = ggml_new_tensor_4d(c, GGML_TYPE_F16, nl, G, 1, S); M.assign((size_t) nl*G*S, -INFINITY); for (int j = 0; j < nq; j++) for (int i = 0; i <= past + j; i++) M[(size_t) j*nl + i] = 0;
    const float sc = 1.0f/16; o = lists ? ggml_flash_attn_ext_rows(c, q, k, v, m, r, sc, 0, 0) : ggml_flash_attn_ext(c, q, k, v, m, sc, 0, 0); ggml_prec_set_acc(o, GGML_PREC_F32);
    ggml_cgraph * g = ggml_new_graph(c); ggml_build_forward_expand(g, o); ggml_backend_buffer_t b = ggml_backend_alloc_ctx_tensors(c, be); if (!b || !ggml_backend_supports_op(be, o)) { printf("STEP not supported\n"); return {}; }
    put(q, Qp); put(k, K); put(v, W); put(m, M); if (r) ggml_backend_tensor_set(r, R.data(), 0, R.size()*4);
    if (ggml_backend_graph_compute(be, g) != GGML_STATUS_SUCCESS) { printf("STEP failed\n"); return {}; }
    V O(ggml_nelements(o)); ggml_backend_tensor_get(o, O.data(), 0, O.size()*4); ggml_backend_buffer_free(b); ggml_free(c); O.resize((size_t) d*H*nq); return O;   // [d, H, token]
}
int main() {
    ggml_backend_load_all();
    for (size_t n = 0; n < ggml_backend_dev_count(); n++) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(n); if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_ACCEL) continue; ggml_backend_t be = ggml_backend_dev_init(dev, nullptr);
        struct { int nq, past; float peak; } T[] = { { 384, 11, 3 }, { 384, 11, 1 }, { 64, 395, 3 }, { 459, 0, 3 }, { 8, 459, 3 }, { 1, 459, 3 } };
        for (auto & t : T) {
            const int seen = t.past + t.nq, nkv = (seen + 255)/256*256; V ref; std::vector<V> first;
            for (int fill = 0; fill < 3; fill++) {
                std::mt19937 rn(7), hn(9); std::normal_distribution<float> N(0, 1); V Q((size_t) d*t.nq*H), K((size_t) d*nkv*KH), W(K.size());
                for (auto & x : Q) x = N(rn)*t.peak;
                for (int h = 0; h < KH; h++) for (int j = 0; j < nkv; j++) for (int i = 0; i < d; i++) { size_t at = ((size_t) h*nkv + j)*d + i; float a = N(rn)*2, e = N(rn)*0.3f, z = std::fabs(N(hn))*0.3f*(fill == 0 ? 0 : fill == 1 ? 1 : -1); K[at] = j < seen ? a : z; W[at] = j < seen ? e : z; }
                for (auto * x : { &K, &W }) for (auto & y : *x) y = ggml_fp16_to_fp32(ggml_fp32_to_fp16(y));
                if (ref.empty()) { ref.resize((size_t) d*H*t.nq); std::vector<double> s(seen), a(d); for (int j = 0; j < t.nq; j++) for (int h = 0; h < H; h++) { const int kh = h/(H/KH), see = t.past + j + 1; double mx = -1e300, z = 0; for (int i = 0; i < see; i++) { double x = 0; for (int l = 0; l < d; l++) x += (double) Q[((size_t) h*t.nq + j)*d + l]*K[((size_t) kh*nkv + i)*d + l]; s[i] = x/16; mx = std::max(mx, s[i]); }
                    std::fill(a.begin(), a.end(), 0); for (int i = 0; i < see; i++) { double p = std::exp(s[i] - mx); z += p; for (int l = 0; l < d; l++) a[l] += p*W[((size_t) kh*nkv + i)*d + l]; } for (int l = 0; l < d; l++) ref[((size_t) j*H + h)*d + l] = a[l]/z; } }
                for (int lists = 0; lists < 2; lists++) {
                    V o = run(be, lists, t.nq, nkv, t.past, Q, K, W); if (o.empty()) { first.push_back(o); continue; } double e = 0, r = 0, mx = 0; for (size_t i = 0; i < o.size(); i++) { double x = o[i] - ref[i]; e += x*x; r += (double) ref[i]*ref[i]; mx = std::max(mx, std::fabs(x)); }
                    if (fill == 0) first.push_back(o); size_t ne = 0; if (fill && first[lists].size()) for (size_t i = 0; i < o.size(); i++) ne += o[i] != first[lists][i];
                    printf("STEP %-8s tokens %3d after %3d, scores x%.0f | %-15s | hidden cells %-8s | error against fp64: relative %.3e largest %.3e | other than with zeros: %zu of %zu\n", ggml_backend_dev_name(dev), t.nq, t.past, t.peak, lists ? "lists of cells" : "all, with mask", fill == 0 ? "zero" : fill == 1 ? "positive" : "negative", std::sqrt(e/r), mx, ne, o.size()); fflush(stdout);
                }
            }
        }
        ggml_backend_free(be);
    }
}
