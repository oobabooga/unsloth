// One flash attention node with a causal mask. The cells behind the prompt are masked (-inf); only their contents change between runs.
// Every result is compared with the zero-filled run and with a double precision reference. args: LIBDIR(or -)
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
#include <dlfcn.h>
int main(int argc, char ** argv) {
    if (argc > 1 && strcmp(argv[1], "-")) ggml_backend_load_all_from_path(argv[1]); else ggml_backend_load_all();
    std::vector<ggml_backend_dev_t> devs; for (size_t i = 0; i < ggml_backend_dev_count(); i++) devs.push_back(ggml_backend_dev_get(i));
    struct Case { int D, H, HK, nq, nkv; float qs; };
    std::vector<Case> cs; for (int nq : {161, 168, 171, 176, 192}) { cs.push_back({128, 16, 8, nq, 256, 3}); cs.push_back({256, 8, 1, nq, 256, 3}); } cs.push_back({512, 8, 1, 161, 256, 3}); cs.push_back({128, 32, 8, 500, 512, 3}); cs.push_back({128, 16, 8, 1, 256, 3});
    void (*setp)(ggml_tensor *, ggml_prec) = (void (*)(ggml_tensor *, ggml_prec)) dlsym(RTLD_DEFAULT, "ggml_prec_set_acc"); if (!setp) setp = (void (*)(ggml_tensor *, ggml_prec)) dlsym(RTLD_DEFAULT, "ggml_flash_attn_ext_set_prec"); printf("precision call %s\n", setp ? "found" : "MISSING");
    for (auto dev : devs) {
        ggml_backend_t be = ggml_backend_dev_init(dev, nullptr); if (!be) continue; printf("DEVICE %s %s\n", ggml_backend_dev_name(dev), ggml_backend_dev_description(dev));
        for (auto & c : cs) {
            const int past = c.nq == 1 ? 170 : 0, used = past + c.nq;
            ggml_context * ctx = ggml_init({ggml_tensor_overhead()*8 + ggml_graph_overhead(), nullptr, true});
            ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, c.D, c.nq, c.H, 1), * k = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, c.D, c.nkv, c.HK, 1), * v = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, c.D, c.nkv, c.HK, 1), * m = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, c.nkv, c.nq, 1, 1);
            const float scale = 1/std::sqrt((float) c.D); ggml_tensor * o = ggml_flash_attn_ext(ctx, q, k, v, m, scale, 0, 0); if (setp) setp(o, GGML_PREC_F32);
            ggml_cgraph * g = ggml_new_graph(ctx); ggml_build_forward_expand(g, o); if (!ggml_backend_supports_op(be, o)) { printf("  D %d unsupported\n", c.D); ggml_free(ctx); continue; }
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be); if (!buf) return 4;
            std::mt19937 r(1); std::normal_distribution<float> nd; const size_t nQ = ggml_nelements(q), nK = ggml_nelements(k);
            std::vector<float> Q(nQ), K(nK), V(nK), A(nK), B(nK), M((size_t) c.nkv*c.nq); for (auto & x : Q) x = nd(r)*c.qs; for (auto & x : K) x = nd(r); for (auto & x : V) x = nd(r); for (auto & x : A) x = nd(r); for (auto & x : B) x = nd(r);
            for (int i = 0; i < c.nq; i++) for (int j = 0; j < c.nkv; j++) M[(size_t) i*c.nkv + j] = j <= past + i ? 0 : -INFINITY;
            std::vector<ggml_fp16_t> h(M.size()); ggml_fp32_to_fp16_row(M.data(), h.data(), M.size()); ggml_backend_tensor_set(m, h.data(), 0, ggml_nbytes(m)); ggml_backend_tensor_set(q, Q.data(), 0, ggml_nbytes(q));
            std::vector<ggml_fp16_t> hk(nK), hv(nK); std::vector<float> K2(nK), V2(nK); ggml_fp32_to_fp16_row(K.data(), hk.data(), nK); ggml_fp32_to_fp16_row(V.data(), hv.data(), nK); ggml_fp16_to_fp32_row(hk.data(), K2.data(), nK); ggml_fp16_to_fp32_row(hv.data(), V2.data(), nK);
            const size_t nO = ggml_nelements(o); std::vector<double> ref(nO);
            for (int a = 0; a < c.H; a++) for (int i = 0; i < c.nq; i++) { const int hk_ = a/(c.H/c.HK); std::vector<double> s(past + i + 1); double mx = -1e300, z = 0; const float * qi = &Q[((size_t) a*c.nq + i)*c.D];
                for (int j = 0; j <= past + i; j++) { double t = 0; const float * kj = &K2[((size_t) hk_*c.nkv + j)*c.D]; for (int d = 0; d < c.D; d++) t += (double) qi[d]*kj[d]; s[j] = t*scale; mx = std::max(mx, s[j]); }
                for (auto & x : s) { x = std::exp(x - mx); z += x; } double * out = &ref[((size_t) i*c.H + a)*c.D]; for (int j = 0; j <= past + i; j++) { const float * vj = &V2[((size_t) hk_*c.nkv + j)*c.D]; const double w = s[j]/z; for (int d = 0; d < c.D; d++) out[d] += w*vj[d]; } }
            std::vector<float> zero, out(nO);
            auto run = [&](const char * name, const std::vector<float> * f, float mul) {
                std::vector<float> k1 = K, v1 = V; for (int a = 0; a < c.HK; a++) for (int j = used; j < c.nkv; j++) for (int d = 0; d < c.D; d++) { const size_t i = ((size_t) a*c.nkv + j)*c.D + d; k1[i] = f ? (*f)[i]*mul : 0; v1[i] = f ? (*f)[nK - 1 - i]*mul : 0; }
                ggml_fp32_to_fp16_row(k1.data(), hk.data(), nK); ggml_fp32_to_fp16_row(v1.data(), hv.data(), nK); ggml_backend_tensor_set(k, hk.data(), 0, ggml_nbytes(k)); ggml_backend_tensor_set(v, hv.data(), 0, ggml_nbytes(v));
                ggml_backend_graph_compute(be, g); ggml_backend_tensor_get(o, out.data(), 0, nO*4); if (zero.empty()) zero = out;
                size_t n = 0, bad = 0, lastq = 0; double e2 = 0, d2 = 0, r2 = 0, worst = 0, firstq = 1e9; for (size_t i = 0; i < nO; i++) { if (!std::isfinite(out[i])) bad++; const double e = out[i] - ref[i], d = (double) out[i] - zero[i]; e2 += e*e; d2 += d*d; r2 += ref[i]*ref[i]; worst = std::max(worst, std::fabs(d)); if (memcmp(&out[i], &zero[i], 4)) { n++; const size_t t = i/((size_t) c.D*c.H); lastq = std::max(lastq, t); firstq = std::min(firstq, (double) t); } }
                printf("  FA D %d H %d/%d q %d kv %d behind %-9s error against f64 %.3e | against zeros: changed %zu of %zu, relative %.3e, largest %.3e, rows %d..%zu, not finite %zu\n", c.D, c.H, c.HK, c.nq, c.nkv, name, std::sqrt(e2/r2), n, nO, std::sqrt(d2/r2), worst, n ? (int) firstq : -1, lastq, bad); fflush(stdout);
            };
            run("zeros", nullptr, 0); run("zeros", nullptr, 0); run("text a", &A, 1); run("text b", &B, 1); run("a x 0.01", &A, 0.01f); run("a x 100", &A, 100); run("zeros", nullptr, 0);
            ggml_backend_buffer_free(buf); ggml_free(ctx);
        }
        ggml_backend_free(be);
    }
    return 0;
}
