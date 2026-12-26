// Five ways to run one 3x3x3 convolution of a video decoder on a Vulkan device, same input, same weights.
//   bench-conv3d LAYER DESIGN [strip MiB]     prints ms, TFLOPS (of the plain convolution) and the error against double precision
// Designs: direct = ggml's 3D kernel (what main uses for large layers); strips = the patch (im2col F16 + ggml's matrix product);
// concat = strips joined with ggml_concat; gemm = frames as channels, 2D im2col + matrix product, a few frames at a time; metal: "patch" = the engine's own path.
// amd = strips, im2col F32 + the fork's FP16 product for AMD cards (sd.cpp #168); taps = one 2D convolution, frames as channels;
// wino = Winograd F(4x4,3x3) from ggml operations, 4 times fewer multiplications. One process per cell: a lost device ends only that cell.
#include "core/ggml_extend.h"
#include "core/ggml_extend_backend.h"
#include "core/ggml_extensions.h"
#include "core/ggml_runner.h"
#include "ggml-backend.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>
struct Layer { const char* name; int64_t w, h, t, ic, oc; int pad; };  // t counts the two padding frames
static const Layer layers[] = {
    {"ltx-1024-4096", 40, 24, 18, 1024, 4096, 1}, {"ltx-512", 160, 88, 18, 512, 512, 1}, {"ltx-256", 160, 88, 34, 256, 256, 1}, {"ltx-128", 320, 176, 34, 128, 128, 1},
    {"wan-1024-512", 322, 178, 6, 1024, 512, 0}, {"wan-256", 642, 354, 6, 256, 256, 0}, {"ltx-512-clip", 160, 88, 63, 512, 512, 1},
    {"check-64", 64, 48, 6, 64, 64, 1}, {"check-512", 32, 32, 5, 512, 256, 1}, {"check-wan", 66, 50, 6, 96, 64, 0}};
using T = ggml_tensor*;
static ggml_context* ctx;
#ifdef __APPLE__
static const char* DEV = "MTL";
#else
static const char* DEV = "Vulkan";
#endif
static T cont(T a, int x, int y, int z, int w) { return ggml_cont(ctx, ggml_permute(ctx, a, x, y, z, w)); }
int main(int argc, char** argv) {
    if (argc < 3) return 2;
    const Layer* l = nullptr; for (auto& x : layers) if (!std::strcmp(x.name, argv[1])) l = &x;
    if (!l) return 2;
    const std::string design = argv[2]; const char* mib = argc > 3 ? argv[3] : "1024";
    ggml_backend_load_all(); ggml_backend_t gpu = nullptr;
    for (size_t i = 0; i < ggml_backend_dev_count() && !gpu; ++i) if (!std::strncmp(ggml_backend_dev_name(ggml_backend_dev_get(i)), DEV, 3)) { gpu = ggml_backend_dev_init(ggml_backend_dev_get(i), nullptr); std::printf("device %s\n", ggml_backend_dev_description(ggml_backend_dev_get(i))); }
    if (!gpu) return 3;
    sd_ggml_register_extensions(gpu); auto cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    ctx = ggml_init({8192 * ggml_tensor_overhead() + 2 * ggml_graph_overhead_custom(8192, false), nullptr, true});
    const int64_t W = l->w, H = l->h, TT = l->t, IC = l->ic, OC = l->oc, OD = TT - 2, OW = W + 2 * l->pad - 2, OH = H + 2 * l->pad - 2; const int p = l->pad;
    T x = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, W, H, TT, IC), w = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 3, 3, 3, IC * OC), ww = nullptr, wt = nullptr, bt = nullptr, at = nullptr, dummy = nullptr;
    if (design == "wino") { ww = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, 3 * IC, OC, 36); bt = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 36, 36); at = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 36, 16); dummy = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 6, 6, TT * IC, 1); }
    if (design == "taps" || design == "gemm") wt = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 3, 3, 3 * IC, OC);
    auto inputs = ggml_backend_alloc_ctx_tensors(ctx, gpu); if (!inputs) { std::printf("CELL %s %s no memory\n", l->name, argv[2]); return 1; }
    // Smooth pictures plus noise, like real activations, instead of white noise only.
    std::mt19937 rng(7); std::normal_distribution<float> normal(0.f, 1.f); std::vector<float> some(1 << 20); for (auto& v : some) v = normal(rng);
    std::vector<float> xv(ggml_nelements(x)); std::vector<ggml_fp16_t> wv(ggml_nelements(w));
    for (int64_t c = 0, i = 0; c < IC; ++c) { const float level = 1.5f * some[c * 31 % some.size()]; for (int64_t k = 0; k < W * H * TT; ++k, ++i) xv[i] = level + 0.5f * some[(i * 7 + i / 1048573) & (some.size() - 1)]; }
    for (size_t i = 0; i < wv.size(); ++i) wv[i] = ggml_fp32_to_fp16(some[(i * 5 + i / 1048571) & (some.size() - 1)] / std::sqrt(27.f * IC));
    ggml_backend_tensor_set(x, xv.data(), 0, ggml_nbytes(x)); ggml_backend_tensor_set(w, wv.data(), 0, ggml_nbytes(w));
    if (wt) {  // [3,3,time,ic,oc] -> [3,3,ic,time,oc]
        std::vector<ggml_fp16_t> v(wv.size()); for (int64_t o = 0; o < OC; ++o) for (int64_t c = 0; c < IC; ++c) for (int64_t t = 0; t < 3; ++t) std::copy_n(&wv[((o * IC + c) * 3 + t) * 9], 9, &v[((o * 3 + t) * IC + c) * 9]);
        ggml_backend_tensor_set(wt, v.data(), 0, ggml_nbytes(wt));
    }
    if (ww) {
        const double B[6][6] = {{4, 0, -5, 0, 1, 0}, {0, -4, -4, 1, 1, 0}, {0, 4, -4, -1, 1, 0}, {0, -2, -1, 2, 1, 0}, {0, 2, -1, -2, 1, 0}, {0, 4, 0, -5, 0, 1}};
        const double G[6][3] = {{1. / 4, 0, 0}, {-1. / 6, -1. / 6, -1. / 6}, {-1. / 6, 1. / 6, -1. / 6}, {1. / 24, 1. / 12, 1. / 6}, {1. / 24, -1. / 12, 1. / 6}, {0, 0, 1}};
        const double A[4][6] = {{1, 1, 1, 1, 1, 0}, {0, 1, -1, 2, -2, 0}, {0, 1, 1, 4, 4, 0}, {0, 1, -1, 8, -8, 1}};
        std::vector<ggml_fp16_t> b(36 * 36), v(ggml_nelements(ww)); std::vector<float> a(36 * 16);
        for (int i = 0; i < 36; ++i) for (int j = 0; j < 36; ++j) b[i * 36 + j] = ggml_fp32_to_fp16(float(B[i / 6][j / 6] * B[i % 6][j % 6]));
        for (int i = 0; i < 16; ++i) for (int j = 0; j < 36; ++j) a[i * 36 + j] = float(A[i / 4][j / 6] * A[i % 4][j % 6]);
        for (int64_t o = 0; o < OC; ++o) for (int64_t c = 0; c < IC; ++c) for (int64_t t = 0; t < 3; ++t) {
            const ggml_fp16_t* k = &wv[((o * IC + c) * 3 + t) * 9]; double m[6][3];
            for (int i = 0; i < 6; ++i) for (int j = 0; j < 3; ++j) { m[i][j] = 0; for (int q = 0; q < 3; ++q) m[i][j] += G[i][q] * ggml_fp16_to_fp32(k[q * 3 + j]); }
            for (int i = 0; i < 6; ++i) for (int j = 0; j < 6; ++j) { double s = 0; for (int q = 0; q < 3; ++q) s += m[i][q] * G[j][q]; v[((i * 6 + j) * OC + o) * 3 * IC + t * IC + c] = ggml_fp32_to_fp16(float(s)); }
        }
        ggml_backend_tensor_set(ww, v.data(), 0, ggml_nbytes(ww)); ggml_backend_tensor_set(bt, b.data(), 0, ggml_nbytes(bt)); ggml_backend_tensor_set(at, a.data(), 0, ggml_nbytes(at));
    }
    GGMLRunnerContext runner; runner.backend = gpu; runner.ggml_ctx = ctx; T out = nullptr;
    if (design == "direct") out = ggml_conv_3d_direct(ctx, w, x, 1, 1, 1, p, p, 0, 1, 1, 1, IC, 1, OC);
    else if (design == "patch") out = ggml_ext_conv_3d(&runner, x, w, nullptr, IC, 1, 1, 1, p, p, 0, 1, 1, 1, false, false);
    else if (design == "as2d") {
#ifndef _WIN32
        setenv("SD_CONV3D_AS_2D", "1", 1); if (argc > 3) setenv("SD_CONV3D_GMACS", mib, 1);
#endif
        out = ggml_ext_conv_3d(&runner, x, w, nullptr, IC, 1, 1, 1, p, p, 0, 1, 1, 1, false, false);
        int n2 = 0, n3 = 0; auto g = ggml_new_graph_custom(ctx, 8192, false); ggml_build_forward_expand(g, out);
        for (int i = 0; i < ggml_graph_n_nodes(g); ++i) { n2 += ggml_graph_node(g, i)->op == GGML_OP_CONV_2D; n3 += ggml_graph_node(g, i)->op == GGML_OP_CONV_3D || ggml_graph_node(g, i)->op == GGML_OP_IM2COL_3D; }
        if (!n2 || n3) { std::printf("CELL %s as2d VOID conv2d=%d conv3d=%d\n", l->name, n2, n3); return 1; }
        std::printf("parts=%d\n", n2);
    } else if (design == "strips") {
#ifdef _WIN32
        _putenv_s("SD_VULKAN_CONV3D_STRIPS", mib);
#else
        setenv("SD_VULKAN_CONV3D_STRIPS", mib, 1);
#endif
        out = ggml_ext_conv_3d(&runner, x, w, nullptr, IC, 1, 1, 1, p, p, 0, 1, 1, 1, false, false);
    } else if (design == "gemm") {
        T c = cont(x, 0, 1, 3, 2);  // [W,H,IC,T]
        std::vector<T> s; const int64_t some = std::max<int64_t>(1, std::atoll(mib) * 1048576 / (OW * OH * 27 * IC * 2));
        T k = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 3, 3, 3 * IC, 1);  // only its shape is read
        for (int64_t f = 0; f < OD; f += some) {
            const int64_t n = std::min(some, OD - f); auto g = [&](int k) { return ggml_view_4d(ctx, c, W, H, IC, n, c->nb[1], c->nb[2], c->nb[3], (f + k) * c->nb[3]); };
            T v = ggml_concat(ctx, ggml_concat(ctx, g(0), g(1), 2), g(2), 2);  // Metal reads only contiguous input here
            T m = ggml_im2col(ctx, k, v, 1, 1, p, p, 1, 1, true, GGML_TYPE_F16);
            T o = ggml_mul_mat(ctx, ggml_reshape_2d(ctx, m, 27 * IC, OW * OH * n), ggml_reshape_2d(ctx, wt, 27 * IC, OC));
            s.push_back(ggml_reshape_4d(ctx, o, OW, OH, n, OC));
        }
        out = ggml_ext_vec_concat(&runner, s, 2);
    } else if (design == "amd" || design == "concat") {  // interior strips read a view, the outer ones a padded copy
        std::vector<T> s; const int64_t rows = std::max<int64_t>(1, std::atoll(mib) * 1048576 / (OW * OD * 27 * IC * (design == "amd" ? 4 : 2)));
        for (int64_t y = 0; y < OH; y += rows) {
            const int64_t top = y - p, bottom = std::min(OH, y + rows) - 1 - p + 3, up = std::max<int64_t>(0, -top), down = std::max<int64_t>(0, bottom - H);
            T in = ggml_ext_slice(&runner, x, 1, top + up, bottom - down, up + down > 0); in = ggml_ext_pad_ext(&runner, in, 0, 0, up, down, 0, 0, 0, 0);
            T m = ggml_im2col_3d(ctx, w, in, IC, 1, 1, 1, p, 0, 0, 1, 1, 1, design == "amd" ? GGML_TYPE_F32 : GGML_TYPE_F16); const int64_t r = m->ne[2];
            if (design == "concat") { s.push_back(ggml_reshape_4d(ctx, ggml_mul_mat(ctx, ggml_reshape_2d(ctx, m, 27 * IC, OW * r * OD), ggml_reshape_2d(ctx, w, 27 * IC, OC)), OW, r, OD, OC)); continue; }
            T o = ggml_mul_mat(ctx, ggml_reshape_2d(ctx, w, 27 * IC, OC), ggml_reshape_2d(ctx, m, 27 * IC, OW * r * OD));
            s.push_back(ggml_reshape_4d(ctx, ggml_cont(ctx, ggml_transpose(ctx, o)), OW, r, OD, OC));
        }
        out = ggml_ext_vec_concat(&runner, s, 1);
    } else if (design == "taps") {
        T c = cont(x, 0, 1, 3, 2);  // [W,H,IC,T]
        auto f = [&](int k) { return ggml_view_4d(ctx, c, W, H, IC, OD, c->nb[1], c->nb[2], c->nb[3], k * c->nb[3]); };
        T s = ggml_concat(ctx, ggml_concat(ctx, f(0), f(1), 2), f(2), 2);
        out = cont(ggml_conv_2d_direct(ctx, wt, s, 1, 1, p, p, 1, 1), 0, 1, 3, 2);
    } else if (design == "wino") {
        const int64_t nx = OW / 4, ny = OH / 4, n = nx * ny; if (OW % 4 || OH % 4) return 2;
        T m = ggml_im2col(ctx, dummy, ggml_reshape_4d(ctx, x, W, H, TT * IC, 1), 4, 4, p, p, 1, 1, true, GGML_TYPE_F16);
        T u = ggml_mul_mat(ctx, bt, ggml_reshape_2d(ctx, m, 36, TT * IC * n));
        u   = ggml_cast(ctx, ggml_permute(ctx, ggml_reshape_4d(ctx, u, 36, TT, IC, n), 3, 1, 0, 2), GGML_TYPE_F16);  // [IC,T,n,36]
        auto f = [&](int k) { return ggml_view_4d(ctx, u, IC, OD, n, 36, u->nb[1], u->nb[2], u->nb[3], k * u->nb[1]); };
        T s = ggml_concat(ctx, ggml_concat(ctx, f(0), f(1), 0), f(2), 0);
        T y = ggml_mul_mat(ctx, ww, ggml_reshape_3d(ctx, s, 3 * IC, OD * n, 36));               // [OC,OD*n,36]
        y   = cont(ggml_reshape_4d(ctx, y, OC, OD, n, 36), 2, 1, 3, 0);                          // [36,OD,OC,n]
        y   = ggml_mul_mat(ctx, at, ggml_reshape_2d(ctx, y, 36, OD * OC * n));                   // [16,...]
        y   = cont(ggml_reshape_4d(ctx, y, 4, 4 * OD * OC, nx, ny), 0, 2, 1, 3);                 // [4,nx,4*OD*OC,ny]
        out = ggml_reshape_4d(ctx, cont(ggml_reshape_4d(ctx, y, OW, 4, OD * OC, ny), 0, 1, 3, 2), OW, OH, OD, OC);
    } else return 2;
    ggml_set_output(out); auto graph = ggml_new_graph_custom(ctx, 8192, false); ggml_build_forward_expand(graph, out); int off = 0;
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) off += !ggml_backend_supports_op(gpu, ggml_graph_node(graph, i));
    if (off) { std::printf("CELL %s %s SKIP: %d operations would run on the processor\n", l->name, argv[2], off); return 0; }
    ggml_backend_t both[] = {gpu, cpu}; auto sched = ggml_backend_sched_new(both, nullptr, 2, 8192, false, true); bool ok = ggml_backend_sched_alloc_graph(sched, graph); std::vector<double> ms;
    for (int r = 0; ok && r < 5; ++r) { const auto t0 = std::chrono::steady_clock::now(); ok = ggml_backend_sched_graph_compute(sched, graph) == GGML_STATUS_SUCCESS; ggml_backend_sched_synchronize(sched); ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count()); }
    if (!ok) { std::printf("CELL %s %s FAILED\n", l->name, argv[2]); return 1; }
    std::vector<float> got(ggml_nelements(out)); ggml_backend_tensor_get(out, got.data(), 0, ggml_nbytes(out)); double num = 0, den = 0, worst = 0; const int64_t step = std::max<int64_t>(1, got.size() / 3000) | 1;
    for (int64_t i = 0; i < (int64_t)got.size(); i += step) {
        const int64_t ow = i % OW, oh = i / OW % OH, od = i / (OW * OH) % OD, oc = i / (OW * OH * OD); double sum = 0;
        for (int64_t c = 0; c < IC; ++c) for (int z = 0; z < 3; ++z) for (int y = 0; y < 3; ++y) for (int v = 0; v < 3; ++v) { const int64_t iw = ow + v - p, ih = oh + y - p; if (iw >= 0 && ih >= 0 && iw < W && ih < H) sum += double(xv[((c * TT + od + z) * H + ih) * W + iw]) * ggml_fp16_to_fp32(wv[(((oc * IC + c) * 3 + z) * 3 + y) * 3 + v]); }
        num += (got[i] - sum) * (got[i] - sum); den += sum * sum; worst = std::max(worst, std::fabs(got[i] - sum));
    }
    const double first = ms[0]; ms.erase(ms.begin()); std::sort(ms.begin(), ms.end()); const double flop = 54.0 * IC * got.size(), med = (ms[1] + ms[2]) / 2; const double e = std::sqrt(num / den);
    std::printf("CELL %s %s%s%s first=%.0f ms=%.1f spread=%.1f tflops=%.2f nodes=%d compute=%.0fMiB error=%.2e worst=%.2e %s\n", l->name, argv[2], argc > 3 ? "-" : "", argc > 3 ? argv[3] : "", first, med, ms.back() - ms[0], flop / med / 1e9, ggml_graph_n_nodes(graph), ggml_backend_sched_get_buffer_size(sched, gpu) / 1048576.0, e, worst, e < 2e-2 ? "OK" : "WRONG");
    return e < 2e-2 ? 0 : 1;
}
