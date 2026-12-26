// bench-limit FRAMES [parts]: one 3D convolution of LTX-2.5's 512-channel stage at 1280x704 as a single step, or cut into parts. One process per cell.
#include "core/ggml_extend.h"
#include "core/ggml_extend_backend.h"
#include "core/ggml_runner.h"
#include "ggml-backend.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
int main(int argc, char** argv) {
    if (argc < 2) return 2;
    const int64_t od = std::atoll(argv[1]); const bool parts = argc > 2;
    ggml_backend_load_all(); ggml_backend_t gpu = nullptr;
    for (size_t i = 0; i < ggml_backend_dev_count() && !gpu; ++i) if (!std::strncmp(ggml_backend_dev_name(ggml_backend_dev_get(i)), "Vulkan", 6)) gpu = ggml_backend_dev_init(ggml_backend_dev_get(i), nullptr);
    if (!gpu) return 3;
    auto ctx = ggml_init({4096 * ggml_tensor_overhead() + ggml_graph_overhead_custom(4096, false), nullptr, true});
    auto x = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 160, 88, od + 2, 512); auto w = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 3, 3, 3, 512 * 512);
    auto buf = ggml_backend_alloc_ctx_tensors(ctx, gpu); if (!buf) { std::printf("LIMIT %lld no memory\n", (long long)od); return 1; }
    ggml_backend_buffer_clear(buf, 0);
    GGMLRunnerContext r; r.backend = gpu; r.ggml_ctx = ctx;
    auto out = parts ? ggml_ext_conv_3d(&r, x, w, nullptr, 512, 1, 1, 1, 1, 1, 0, 1, 1, 1, false, true) : ggml_conv_3d_direct(ctx, w, x, 1, 1, 1, 1, 1, 0, 1, 1, 1, 512, 1, 512);
    auto g = ggml_new_graph_custom(ctx, 4096, false); ggml_build_forward_expand(g, out); int n = 0; for (int i = 0; i < ggml_graph_n_nodes(g); ++i) n += ggml_graph_node(g, i)->op == GGML_OP_CONV_3D;
    auto alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(gpu)); if (!ggml_gallocr_alloc_graph(alloc, g)) { std::printf("LIMIT %lld no memory\n", (long long)od); return 1; }
    for (int i = 0; i < 3; ++i) {
        const auto t = std::chrono::steady_clock::now(); bool ok = false;
        try { ok = ggml_backend_graph_compute(gpu, g) == GGML_STATUS_SUCCESS; float one; ggml_backend_tensor_get(out, &one, 0, 4); } catch (...) { ok = false; }
        std::printf("LIMIT frames=%lld steps=%d run=%d ms=%.0f %s\n", (long long)od, n, i, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count(), ok ? "OK" : "LOST"); std::fflush(stdout);
        if (!ok) return 1;
    }
    return 0;
}
