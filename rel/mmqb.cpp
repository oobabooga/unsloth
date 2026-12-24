// mmqb DEV speed|end : kernels for many columns. speed = us per product, Q5_K / Q4_K / Q6_K at 24, 100, 500 columns. end = matrix with odd row counts at the very end of its buffer against the same matrix followed by 0xFF bytes and against the CPU
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static ggml_context * ctx(int n) { ggml_init_params ip = { ggml_tensor_overhead()*n + ggml_graph_overhead(), nullptr, true }; return ggml_init(ip); }
static std::vector<float> run(ggml_backend_t b, ggml_type ty, int64_t K, int64_t R, int nc, const std::vector<uint8_t> & q, const std::vector<float> & y, bool tail, size_t * slack) {
    ggml_context * cw = ctx(4), * cx = ctx(8); ggml_tensor * w = ggml_new_tensor_2d(cw, ty, K, R), * t = tail ? ggml_new_tensor_1d(cw, GGML_TYPE_I8, 1 << 21) : nullptr;
    ggml_tensor * x = ggml_new_tensor_2d(cx, GGML_TYPE_F32, K, nc), * r = ggml_mul_mat(cx, w, x); ggml_cgraph * gf = ggml_new_graph(cx); ggml_build_forward_expand(gf, r);
    ggml_backend_buffer_t bw = ggml_backend_alloc_ctx_tensors(cw, b); ggml_backend_buffer_set_usage(bw, GGML_BACKEND_BUFFER_USAGE_WEIGHTS); ggml_backend_buffer_t bx = ggml_backend_alloc_ctx_tensors(cx, b);
    ggml_backend_tensor_set(w, q.data(), 0, q.size()); if (t) { std::vector<uint8_t> f(1 << 21, 0xFF); ggml_backend_tensor_set(t, f.data(), 0, f.size()); } ggml_backend_tensor_set(x, y.data(), 0, y.size()*4);
    if (slack) *slack = ggml_backend_buffer_get_size(bw) - q.size(); std::vector<float> o(R*nc, NAN);
    if (ggml_backend_graph_compute(b, gf) == GGML_STATUS_SUCCESS) ggml_backend_tensor_get(r, o.data(), 0, o.size()*4);
    ggml_backend_buffer_free(bx); ggml_backend_buffer_free(bw); ggml_free(cw); ggml_free(cx); return o;
}
int main(int argc, char ** argv) {
    ggml_log_set([](ggml_log_level l, const char * t, void *) { if (l == GGML_LOG_LEVEL_ERROR) fputs(t, stdout); }, nullptr); ggml_backend_load_all();
    ggml_backend_t be = ggml_backend_dev_init(ggml_backend_dev_by_name(argv[1]), nullptr);
    if (!strcmp(argv[2], "end")) {
        ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr); int n = 0, bad = 0; double worst = 0;
        for (ggml_type ty : {GGML_TYPE_Q4_K, GGML_TYPE_Q5_K}) for (int64_t K : {65536, 16384, 4096}) for (int64_t R : {1, 15, 17, 31, 33, 45, 63, 65, 97, 127, 129, 1021}) { if (K == 65536 && R > 130) continue;
            std::mt19937 g(R*7 + K); std::normal_distribution<float> D; std::vector<float> f(K*R), im(K, 1.0f); for (float & v : f) v = D(g); std::vector<uint8_t> q(ggml_row_size(ty, K)*R); ggml_quantize_chunk(ty, f.data(), q.data(), 0, R, K, im.data());
            for (int nc : {9, 24, 33, 100}) { std::vector<float> y(K*nc); for (float & v : y) v = D(g); size_t slack = 0; auto a = run(be, ty, K, R, nc, q, y, false, &slack), b = run(be, ty, K, R, nc, q, y, true, nullptr), c = run(cpu, ty, K, R, nc, q, y, false, nullptr);
                double e = 0, s = 0; for (size_t i = 0; i < a.size(); ++i) { e += double(a[i] - c[i])*(a[i] - c[i]); s += double(c[i])*c[i]; } const double nm = e/s; const bool same = !memcmp(a.data(), b.data(), a.size()*4); worst = std::max(worst, nm); ++n;
                if (!same || !(nm < 5e-4)) { ++bad; printf("BAD "); } if (nc == 24 && R == 45 || !same || !(nm < 5e-4)) printf("%s K %lld rows %lld cols %d bytes behind the matrix %zu end %% 4096 = %zu nmse %.2e same with 0xFF behind it %d\n", ggml_type_name(ty), (long long) K, (long long) R, nc, slack, q.size() % 4096, nm, same); } }
        printf("END %d cases, %d bad, worst nmse %.2e\n", n, bad, worst); return bad != 0;
    }
    std::vector<uint8_t> rnd(64u << 20); { std::mt19937_64 g(1); for (size_t i = 0; i + 8 <= rnd.size(); i += 8) { uint64_t v = g(); memcpy(&rnd[i], &v, 8); } }
    for (ggml_type ty : {GGML_TYPE_Q5_K, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K}) for (auto s : {std::pair<int64_t, int64_t>{4096, 12288}, {12288, 4096}, {4096, 4096}, {5120, 17408}}) {
        if (getenv("COLS") && (ty == GGML_TYPE_Q6_K || s.second == 17408 || (s.first == 4096 && s.second == 4096))) continue;
        const int64_t K = s.first, R = s.second; const size_t nb = ggml_row_size(ty, K)*R; const int M = std::min<int64_t>(48, (1100000000 + nb - 1)/nb); ggml_context * cw = ctx(M + 8); std::vector<ggml_tensor *> w; for (int m = 0; m < M; ++m) w.push_back(ggml_new_tensor_2d(cw, ty, K, R));
        ggml_tensor * x = ggml_new_tensor_2d(cw, GGML_TYPE_F32, K, 512), * d = ggml_new_tensor_2d(cw, GGML_TYPE_F32, R, 512); ggml_backend_buffer_t bw = ggml_backend_alloc_ctx_tensors(cw, be); if (!bw) { printf("no memory\n"); continue; } ggml_backend_buffer_set_usage(bw, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        for (int m = 0; m < M; ++m) for (size_t o = 0; o < nb; ) { size_t n = std::min(nb - o, rnd.size() - 4096); ggml_backend_tensor_set(w[m], &rnd[(m*64) % 4096], o, n); o += n; }
        { std::vector<float> f(K*512); std::mt19937 g(2); std::normal_distribution<float> D; for (float & v : f) v = D(g); ggml_backend_tensor_set(x, f.data(), 0, f.size()*4); }
        std::vector<int> cl = {24, 46, 100, 500}; if (getenv("COLS")) { cl.clear(); for (char * q = strtok(strdup(getenv("COLS")), ","); q; q = strtok(nullptr, ",")) cl.push_back(atoi(q)); }
        for (int nc : cl) { ggml_context * cg = ctx(2*M + 8); ggml_cgraph * gf = ggml_new_graph(cg);
            for (int m = 0; m < M; ++m) { ggml_tensor * xv = ggml_view_2d(cg, x, K, nc, x->nb[1], 0); ggml_backend_view_init(xv); ggml_tensor * r = ggml_mul_mat(cg, w[m], xv); ggml_backend_tensor_alloc(bw, r, d->data); ggml_build_forward_expand(gf, r); }
            std::vector<double> t; for (int i = 0; i < 13; ++i) { double t0 = now(); if (ggml_backend_graph_compute(be, gf) != GGML_STATUS_SUCCESS) { printf("compute failed\n"); break; } double e = now() - t0; if (i >= 2) t.push_back(e); }
            std::sort(t.begin(), t.end()); printf("MMQ %-5s %6lld %6lld cols %3d  %9.1f us (min %.1f max %.1f)\n", ggml_type_name(ty), (long long) K, (long long) R, nc, t[t.size()/2]/M*1e6, t[0]/M*1e6, t.back()/M*1e6); fflush(stdout); ggml_free(cg); }
        ggml_backend_buffer_free(bw); ggml_free(cw); }
    ggml_backend_free(be);
}
