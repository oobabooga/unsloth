// softmax_probe: ggml_soft_max on the Vulkan backend vs the CPU backend, rows long enough (> 16384 columns) to take
// ggml-vulkan's 3-pass soft_max_large1/2/3 path. Crafted rows put the row maximum in a workgroup the unpatched
// large2/large3 reduction never samples (512 columns per workgroup; only workgroups 0,1,3,7,15,31,63,127 reach
// max_val), so a spike more than ~88.7 above the sampled maximum overflows exp() to Inf and the row turns NaN.
// Usage: softmax_probe OUT.json   (writes JSON; exit 0 when it ran, whatever it found)
#include "ggml.h"
#include "ggml-backend.h"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

struct Case {
    std::string name;
    int64_t ne0;
    int nrows;
    int kind;  // 0 zeros + spike in workgroup 2; 1 random N(0,3); 2 spike in workgroup 1 (sampled, control);
               // 3 1024 keys at +82 in unsampled workgroups; 4 random N(0,3) + spike 100 in workgroup 2
};

static std::vector<float> make(const Case& c) {
    std::vector<float> x((size_t) c.ne0 * c.nrows, 0.0f);
    std::mt19937 g(1234 + (unsigned) c.ne0 + 7u * (unsigned) c.kind);
    std::normal_distribution<float> n(0.0f, 3.0f);
    for (int r = 0; r < c.nrows; ++r) {
        float* row = x.data() + (size_t) r * c.ne0;
        if (c.kind == 1 || c.kind == 4) {
            for (int64_t i = 0; i < c.ne0; ++i) row[i] = n(g);
        }
        int64_t off = 37 * r;
        if (c.kind == 0 || c.kind == 4) row[(2 * 512 + 5 + off) % c.ne0] = 100.0f;
        if (c.kind == 2) row[(1 * 512 + 5 + off) % c.ne0] = 100.0f;
        if (c.kind == 3) {
            int64_t placed = 0;
            for (int64_t wg = 2; placed < 1024 && wg * 512 < c.ne0; ++wg) {
                if (wg == 3 || wg == 7 || wg == 15 || wg == 31 || wg == 63 || wg == 127) continue;
                for (int k = 0; k < 64 && placed < 1024 && wg * 512 + k < c.ne0; ++k, ++placed) row[wg * 512 + k] = 82.0f;
            }
        }
    }
    return x;
}

static std::vector<float> run(ggml_backend_t be, const std::vector<float>& x, int64_t ne0, int nr, double* ms) {
    ggml_init_params ip = {ggml_tensor_overhead() * 8 + ggml_graph_overhead(), nullptr, true};
    ggml_context* ctx = ggml_init(ip);
    ggml_tensor* a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne0, nr);
    ggml_tensor* y = ggml_soft_max(ctx, a);
    ggml_cgraph* gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, y);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    ggml_backend_tensor_set(a, x.data(), 0, x.size() * sizeof(float));
    ggml_backend_graph_compute(be, gf);
    const int iters = 20;
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) ggml_backend_graph_compute(be, gf);
    auto t1 = std::chrono::steady_clock::now();
    *ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
    std::vector<float> out(x.size());
    ggml_backend_tensor_get(y, out.data(), 0, out.size() * sizeof(float));
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return out;
}

int main(int argc, char** argv) {
    const char* path = argc > 1 ? argv[1] : "softmax_probe.json";
    FILE* f = fopen(path, "w");
    if (!f) return 2;
    // the registry: works for a static build and for GGML_BACKEND_DL (the bundle layout Studio installs)
    ggml_backend_load_all();
    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    ggml_backend_t gpu = ggml_backend_init_by_name("Vulkan0", nullptr);
    if (!cpu) { fprintf(f, "{\"error\": \"no CPU backend\"}\n"); fclose(f); return 0; }
    fprintf(f, "{\"gpu_backend\": \"%s\", \"cases\": [\n", gpu ? ggml_backend_name(gpu) : "none");
    std::vector<Case> cases;
    const int64_t sizes[] = {16384, 16385, 21504, 36864, 65536, 81920};
    const char* kinds[] = {"spike_wg2", "random", "spike_wg1_control", "multikey82", "random_plus_spike_wg2"};
    for (int64_t s : sizes)
        for (int k = 0; k < 5; ++k) cases.push_back({std::string(kinds[k]) + "_" + std::to_string(s), s, 8, k});
    bool first = true;
    for (const Case& c : cases) {
        std::vector<float> x = make(c);
        double ms_cpu = 0, ms_gpu = -1;
        std::vector<float> ref = run(cpu, x, c.ne0, c.nrows, &ms_cpu);
        std::vector<float> got = gpu ? run(gpu, x, c.ne0, c.nrows, &ms_gpu) : ref;
        long nan_n = 0, inf_n = 0, ref_nan = 0, bad_rows = 0;
        double max_err = 0, max_rowsum_err = 0;
        for (int r = 0; r < c.nrows; ++r) {
            double sum = 0;
            bool bad = false;
            for (int64_t i = 0; i < c.ne0; ++i) {
                size_t j = (size_t) r * c.ne0 + i;
                float v = got[j];
                if (std::isnan(ref[j])) ++ref_nan;
                if (std::isnan(v)) { ++nan_n; bad = true; continue; }
                if (std::isinf(v)) { ++inf_n; bad = true; continue; }
                double e = std::fabs((double) v - (double) ref[j]);
                if (e > max_err) max_err = e;
                if (e > 1e-3) bad = true;
                sum += v;
            }
            double rs = std::fabs(sum - 1.0);
            if (rs > max_rowsum_err) max_rowsum_err = rs;
            if (bad) ++bad_rows;
        }
        fprintf(f, "%s  {\"name\": \"%s\", \"ne0\": %lld, \"rows\": %d, \"nan\": %ld, \"inf\": %ld, \"cpu_nan\": %ld, "
                   "\"bad_rows\": %ld, \"max_abs_err\": %.6g, \"max_rowsum_err\": %.6g, \"ms_cpu\": %.4f, \"ms_gpu\": %.4f}",
                first ? "" : ",\n", c.name.c_str(), (long long) c.ne0, c.nrows, nan_n, inf_n, ref_nan, bad_rows, max_err,
                max_rowsum_err, ms_cpu, ms_gpu);
        first = false;
        fflush(f);
    }
    fprintf(f, "\n]}\n");
    fclose(f);
    if (gpu) ggml_backend_free(gpu);
    ggml_backend_free(cpu);
    return 0;
}
