// bench-norm SHAPE STEP : time of one step of the video decoders' channel norm on the Vulkan card, one process per cell.
// STEP: first = [W,H,T,C] -> [C,W,H,T]; rms = the norm; back = 4D permute back (today); back2d = the same as a 2D transpose; old / new = all three.
#include "core/ggml_extend.h"
#include "core/ggml_extend_backend.h"
#include "core/ggml_runner.h"
#include "ggml-backend.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>
struct Shape { const char* name; int64_t w, h, t, c; };
static const Shape shapes[] = {{"tiny", 34, 18, 5, 48}, {"wan-1024", 160, 88, 4, 1024}, {"wan-512", 320, 176, 4, 512}, {"wan-256", 640, 352, 4, 256}, {"wan-480", 240, 144, 4, 256},
    {"ltx-512-mid", 120, 64, 13, 512}, {"ltx-256-mid", 120, 64, 49, 256}, {"ltx-128-mid", 240, 128, 49, 128}, {"ltx-512", 160, 88, 31, 512}, {"ltx-256", 160, 88, 121, 256}, {"ltx-128", 320, 176, 121, 128}};
using T = ggml_tensor*;
int main(int argc, char** argv) {
    if (argc < 3) return 2;
    const Shape* s = nullptr; for (auto& x : shapes) if (!std::strcmp(x.name, argv[1])) s = &x;
    if (!s) return 2;
    const std::string step = argv[2]; const bool channels_first = step == "rms" || step == "back" || step == "back2d";
    ggml_backend_load_all(); ggml_backend_t gpu = nullptr;
    for (size_t i = 0; i < ggml_backend_dev_count() && !gpu; ++i) if (!std::strncmp(ggml_backend_dev_name(ggml_backend_dev_get(i)), "Vulkan", 6)) { gpu = ggml_backend_dev_init(ggml_backend_dev_get(i), nullptr); std::printf("device %s\n", ggml_backend_dev_description(ggml_backend_dev_get(i))); }
    if (!gpu) return 3;
    auto ctx = ggml_init({256 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true});
    const int64_t W = s->w, H = s->h, D = s->t, C = s->c, N = W * H * D;
    T x = channels_first ? ggml_new_tensor_4d(ctx, GGML_TYPE_F32, C, W, H, D) : ggml_new_tensor_4d(ctx, GGML_TYPE_F32, W, H, D, C);
    auto in = ggml_backend_alloc_ctx_tensors(ctx, gpu); if (!in) { std::printf("CELL %s %s no memory\n", s->name, argv[2]); return 1; }
    std::mt19937 rng(7); std::normal_distribution<float> normal(0.f, 1.f); std::vector<float> some(1 << 20); for (auto& v : some) v = normal(rng);
    std::vector<float> v(N * C); for (size_t i = 0; i < v.size(); ++i) v[i] = some[(i * 7 + i / 1048573) & (some.size() - 1)];
    ggml_backend_tensor_set(x, v.data(), 0, ggml_nbytes(x));
    GGMLRunnerContext r; r.backend = gpu; r.ggml_ctx = ctx;
    auto first = [&](T a) { return ggml_ext_cont(&r, ggml_ext_torch_permute(&r, a, 3, 0, 1, 2)); }; auto back = [&](T a) { return ggml_ext_cont(&r, ggml_ext_torch_permute(&r, a, 1, 2, 3, 0)); };
    auto back2d = [&](T a) { return ggml_reshape_4d(ctx, ggml_cont(ctx, ggml_transpose(ctx, ggml_reshape_2d(ctx, a, C, N))), W, H, D, C); };
    T out = step == "first" ? first(x) : step == "rms" ? ggml_rms_norm(ctx, x, 1e-8f) : step == "back" ? back(x) : step == "back2d" ? back2d(x) : step == "old" ? back(ggml_rms_norm(ctx, first(x), 1e-8f)) : step == "new" ? back2d(ggml_rms_norm(ctx, first(x), 1e-8f)) : nullptr;
    if (!out) return 2;
    ggml_set_output(out); auto g = ggml_new_graph(ctx); ggml_build_forward_expand(g, out); auto alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(gpu));
    if (!ggml_gallocr_alloc_graph(alloc, g)) { std::printf("CELL %s %s no memory\n", s->name, argv[2]); return 1; }
    std::vector<double> ms;
    for (int i = 0; i < 4; ++i) { const auto t0 = std::chrono::steady_clock::now(); if (ggml_backend_graph_compute(gpu, g) != GGML_STATUS_SUCCESS) { std::printf("CELL %s %s FAILED\n", s->name, argv[2]); return 1; } ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count()); if (ms.back() > 8000) break; }
    std::vector<float> got(N * C); ggml_backend_tensor_get(out, got.data(), 0, ggml_nbytes(out));
    // Every 61st position with all its channels against the exact result.
    double num = 0, den = 0; const bool norm = step == "rms" || step == "old" || step == "new", in_first = channels_first, out_first = step == "first" || step == "rms";
    for (int64_t p = 0; p < N; p += 61) { double sq = 0; for (int64_t c = 0; c < C; ++c) { const double a = v[in_first ? p * C + c : c * N + p]; sq += a * a; }
        const double k = norm ? 1 / std::sqrt(sq / C + 1e-8) : 1; for (int64_t c = 0; c < C; ++c) { const double want = k * v[in_first ? p * C + c : c * N + p], have = got[out_first ? p * C + c : c * N + p]; num += (want - have) * (want - have); den += want * want; } }
    const double e = std::sqrt(num / den); const double f = ms[0]; if (ms.size() > 1) ms.erase(ms.begin()); std::sort(ms.begin(), ms.end());
    std::printf("CELL %s %s MiB=%.0f first=%.1f ms=%.1f spread=%.1f error=%.1e %s\n", s->name, argv[2], N * C * 4 / 1048576.0, f, ms[ms.size() / 2], ms.back() - ms[0], e, e < 1e-5 ? "OK" : "WRONG");
    return e < 1e-5 ? 0 : 1;
}
