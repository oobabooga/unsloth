// time of one MUL_MAT per weight shape and token count on the first GPU backend; the kernel is picked by the library and its switches
// usage: mmtime REPEATS ne0xne1[,..] TOKENS[,..]      prints: MM ne0 ne1 tokens median_us min_us
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>
int main(int argc, char ** argv) {
    if (argc != 4) { return 2; }
    ggml_backend_load_all(); ggml_backend_t be = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr); if (!be) { be = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_IGPU, nullptr); } if (!be) { fprintf(stderr, "no GPU\n"); return 3; }
    fprintf(stderr, "device %s\n", ggml_backend_name(be)); const int rep = atoi(argv[1]); std::mt19937 g(1); std::normal_distribution<float> nd(0.0f, 0.02f);
    for (char * s = argv[2]; *s;) {
        const int64_t n0 = strtoll(s, &s, 10); s++; const int64_t n1 = strtoll(s, &s, 10); if (*s == ',') { s++; }
        for (char * t = argv[3]; *t;) {
            const int64_t T = strtoll(t, &t, 10); if (*t == ',') { t++; }
            ggml_init_params ip = { ggml_tensor_overhead()*8 + ggml_graph_overhead(), nullptr, true }; ggml_context * c = ggml_init(ip);
            ggml_tensor * w = ggml_new_tensor_2d(c, GGML_TYPE_Q6_K, n0, n1), * x = ggml_new_tensor_2d(c, GGML_TYPE_F32, n0, T), * r = ggml_mul_mat(c, w, x); ggml_cgraph * gf = ggml_new_graph(c); ggml_build_forward_expand(gf, r);
            ggml_backend_buffer_t b = ggml_backend_alloc_ctx_tensors(c, be); if (!b) { fprintf(stderr, "alloc\n"); return 4; }
            const int64_t R = 64; std::vector<float> f(n0*std::max(R, T)); for (float & v : f) { v = nd(g); } const size_t rs = ggml_row_size(GGML_TYPE_Q6_K, n0); std::vector<uint8_t> q(rs*R); ggml_quantize_chunk(GGML_TYPE_Q6_K, f.data(), q.data(), 0, R, n0, nullptr);
            for (int64_t i = 0; i < n1; i += R) { ggml_backend_tensor_set(w, q.data(), i*rs, std::min(R, n1 - i)*rs); } ggml_backend_tensor_set(x, f.data(), 0, ggml_nbytes(x));
            std::vector<double> us; for (int i = -5; i < rep; i++) { const int64_t t0 = ggml_time_us(); if (ggml_backend_graph_compute(be, gf) != GGML_STATUS_SUCCESS) { return 5; } if (i >= 0) { us.push_back(double(ggml_time_us() - t0)); } }
            std::sort(us.begin(), us.end()); printf("MM %d %d %d %.1f %.1f\n", (int) n0, (int) n1, (int) T, us[us.size()/2], us[0]); fflush(stdout); ggml_backend_buffer_free(b); ggml_free(c);
        }
    }
    ggml_backend_free(be); return 0;
}
