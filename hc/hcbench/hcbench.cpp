// hcbench: time M independent qwen4exp hc mixes (the test-backend-ops HC_MIX2 graph) in one graph on the first GPU.
// Each mix has its own weights (about 4.5 MB per mix), so they do not stay in the caches.
// usage: hcbench [n_mix=80] [reps=30] [type_up=q8_0|q5_k|q6_k|q4_k|iq4_xs] [nt list, default 1..8]
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static ggml_type parse_type(const char * s) {
    if (!strcmp(s, "q5_k")) return GGML_TYPE_Q5_K;
    if (!strcmp(s, "q6_k")) return GGML_TYPE_Q6_K;
    if (!strcmp(s, "q4_k")) return GGML_TYPE_Q4_K;
    if (!strcmp(s, "iq4_xs")) return GGML_TYPE_IQ4_XS;
    return GGML_TYPE_Q8_0;
}

int main(int argc, char ** argv) {
    const int n_mix = argc > 1 ? atoi(argv[1]) : 80;
    const int reps  = argc > 2 ? atoi(argv[2]) : 30;
    const ggml_type type_up = parse_type(argc > 3 ? argv[3] : "q8_0");
    std::vector<int> nts;
    for (int i = 4; i < argc; ++i) nts.push_back(atoi(argv[i]));
    if (nts.empty()) for (int i = 1; i <= 8; ++i) nts.push_back(i);

    ggml_backend_load_all();
    // the first GPU, discrete or integrated (the Radeon 8060S is an IGPU device)
    ggml_backend_dev_t dev = nullptr;
    for (size_t i = 0; i < ggml_backend_dev_count() && !dev; ++i) {
        const auto t = ggml_backend_dev_type(ggml_backend_dev_get(i));
        if (t == GGML_BACKEND_DEVICE_TYPE_GPU || t == GGML_BACKEND_DEVICE_TYPE_IGPU) {
            dev = ggml_backend_dev_get(i);
        }
    }
    if (!dev) { fprintf(stderr, "no GPU device\n"); return 1; }
    ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
    fprintf(stderr, "device %s\n", ggml_backend_dev_description(dev));

    const int64_t n_embd = 2048, hc = 4, n_lo = 256, n_rows = n_lo + hc;
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // host data, quantized once and shared by every mix
    std::vector<float> wd_f(n_embd*hc*n_rows), wu_f(n_lo*n_embd*hc), wn_f(n_embd*hc);
    for (auto & v : wd_f) v = 0.02f*nd(rng);
    for (auto & v : wu_f) v = 0.05f*nd(rng);
    for (auto & v : wn_f) v = 1.0f + 0.1f*nd(rng);
    std::vector<uint8_t> wd_q(ggml_row_size(GGML_TYPE_Q8_0, n_embd*hc)*n_rows), wu_q(ggml_row_size(type_up, n_lo)*n_embd*hc);
    ggml_quantize_chunk(GGML_TYPE_Q8_0, wd_f.data(), wd_q.data(), 0, n_rows, n_embd*hc, nullptr);
    ggml_quantize_chunk(type_up, wu_f.data(), wu_q.data(), 0, n_embd*hc, n_lo, nullptr);

    for (int nt : nts) {
        ggml_init_params ip = { ggml_tensor_overhead()*(size_t)(n_mix*32 + 64) + ggml_graph_overhead_custom(n_mix*32, false), nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_cgraph * gf = ggml_new_graph_custom(ctx, n_mix*32, false);
        std::vector<ggml_tensor *> xs, wns, wds, wus;
        for (int m = 0; m < n_mix; ++m) {
            ggml_tensor * x      = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd, hc, nt);
            ggml_tensor * w_norm = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, hc);
            ggml_tensor * w_down = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, n_embd*hc, n_rows);
            ggml_tensor * w_up   = ggml_new_tensor_2d(ctx, type_up, n_lo, n_embd*hc);
            xs.push_back(x); wns.push_back(w_norm); wds.push_back(w_down); wus.push_back(w_up);

            ggml_tensor * xn = ggml_mul(ctx, ggml_rms_norm(ctx, x, 1e-6f), w_norm);
            xn = ggml_reshape_2d(ctx, xn, n_embd*hc, nt);
            ggml_tensor * lo_inject = ggml_scale(ctx, ggml_mul_mat(ctx, w_down, xn), 1.0f/hc);
            ggml_set_output(lo_inject);
            ggml_tensor * lo = ggml_silu(ctx, ggml_view_2d(ctx, lo_inject, n_lo, nt, lo_inject->nb[1], 0));
            ggml_tensor * gate = ggml_mul_mat(ctx, w_up, lo);
            ggml_tensor * mixed = ggml_dsv4_hc_pre_gated(ctx, ggml_reshape_3d(ctx, xn, n_embd, hc, nt),
                    ggml_reshape_3d(ctx, gate, n_embd, hc, nt), 1.0f/hc);
            ggml_set_output(mixed);
            ggml_build_forward_expand(gf, mixed);
        }
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        std::vector<float> xf(n_embd*hc*nt);
        for (int m = 0; m < n_mix; ++m) {
            for (auto & v : xf) v = nd(rng);
            ggml_backend_tensor_set(xs[m], xf.data(), 0, ggml_nbytes(xs[m]));
            ggml_backend_tensor_set(wns[m], wn_f.data(), 0, ggml_nbytes(wns[m]));
            ggml_backend_tensor_set(wds[m], wd_q.data(), 0, ggml_nbytes(wds[m]));
            ggml_backend_tensor_set(wus[m], wu_q.data(), 0, ggml_nbytes(wus[m]));
        }
        for (int i = 0; i < 3; ++i) ggml_backend_graph_compute(backend, gf);
        std::vector<double> ts;
        for (int i = 0; i < reps; ++i) {
            const auto t0 = std::chrono::steady_clock::now();
            ggml_backend_graph_compute(backend, gf);
            ggml_backend_synchronize(backend);
            ts.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
        }
        std::sort(ts.begin(), ts.end());
        // a checksum of the last mix output, to see that both paths compute the same thing
        ggml_tensor * last = ggml_graph_node(gf, -1);
        std::vector<float> out(ggml_nelements(last));
        ggml_backend_tensor_get(last, out.data(), 0, ggml_nbytes(last));
        double cs = 0.0; for (float v : out) cs += v;
        printf("{\"nt\":%d,\"type_up\":\"%s\",\"n_mix\":%d,\"us_per_mix_med\":%.3f,\"us_per_mix_min\":%.3f,\"checksum\":%.6f}\n",
                nt, ggml_type_name(type_up), n_mix, ts[ts.size()/2]/n_mix, ts[0]/n_mix, cs);
        fflush(stdout);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }
    ggml_backend_free(backend);
    return 0;
}
