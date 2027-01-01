// Three products of Wan's step numbers (256 -> 3072 -> 3072 -> 18432) on the GPU against FP32 on the processor.
// Arms: rows together, rows together with 32-bit precision asked for, one row per matrix. argv[1]: folder with the published weights.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <map>
#include <random>
#include <string>
#include <vector>
#include "model/diffusion/flux.hpp"

static const char* NAMES[] = {"a", "b", "c"};
static const int64_t IN[] = {256, 3072, 3072}, OUT[] = {3072, 3072, 18432};
using Weights = std::map<std::string, std::vector<float>>;

static std::vector<float> run(ggml_backend_t backend, ggml_type type, const Weights& values, int mode, bool exact, const std::vector<float>& steps, double* ms) {
    const int64_t rows = steps.size();
    ggml_context* weights = ggml_init({64 * ggml_tensor_overhead(), nullptr, true});
    std::map<std::string, ggml_tensor*> tensors;
    std::vector<std::shared_ptr<Linear>> layers;
    for (int i = 0; i < 3; i++) {
        const std::string name = "weight";
        const int64_t ne[]     = {IN[i], OUT[i]};
        String2TensorStorage storage;
        storage[name] = TensorStorage(name, exact ? GGML_TYPE_F32 : type, ne, 2, 0);
        layers.push_back(std::make_shared<Linear>(IN[i], OUT[i], true, false, mode == 1));
        layers.back()->init(weights, storage);
        std::map<std::string, ggml_tensor*> own;
        layers.back()->get_param_tensors(own);
        for (auto& [n, t] : own) tensors[std::string(NAMES[i]) + "." + n] = t;
    }
    auto time   = ggml_new_tensor_1d(weights, GGML_TYPE_F32, rows);
    auto buffer = ggml_backend_alloc_ctx_tensors(weights, backend);
    ggml_backend_tensor_set(time, steps.data(), 0, ggml_nbytes(time));
    for (auto& [name, t] : tensors) {
        std::vector<float> v = values.at(name);
        if (name.find("weight") == std::string::npos || type == GGML_TYPE_F32) {
            ggml_backend_tensor_set(t, v.data(), 0, ggml_nbytes(t));
            continue;
        }
        std::vector<char> packed(ggml_row_size(type, t->ne[0]) * t->ne[1]);
        ggml_quantize_chunk(type, v.data(), packed.data(), 0, t->ne[1], t->ne[0], nullptr);
        if (!exact) {
            ggml_backend_tensor_set(t, packed.data(), 0, packed.size());
            continue;
        }
        ggml_get_type_traits(type)->to_float(packed.data(), v.data(), v.size());
        ggml_backend_tensor_set(t, v.data(), 0, ggml_nbytes(t));
    }
    ggml_context* ctx = ggml_init({256 * ggml_tensor_overhead() + ggml_graph_overhead_custom(256, false), nullptr, true});
    auto graph        = ggml_new_graph_custom(ctx, 256, false);
    GGMLRunnerContext runner;
    runner.backend  = backend;
    runner.ggml_ctx = ctx;
    runner.graph    = graph;
    auto x = ggml_ext_timestep_embedding(&runner, time, 256);
    if (mode == 2) x = ggml_reshape_3d(ctx, x, 256, 1, rows);
    for (int i = 0; i < 3; i++) x = layers[i]->forward(&runner, i ? ggml_silu(ctx, x) : x);
    ggml_build_forward_expand(graph, x);
    auto alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    std::vector<float> result;
    if (ggml_gallocr_alloc_graph(alloc, graph) && ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS) {
        result.resize(ggml_nelements(x));
        ggml_backend_tensor_get(x, result.data(), 0, ggml_nbytes(x));
    }
    if (ms) {
        std::vector<double> t;
        for (int i = 0; i < 40; i++) {
            auto at = std::chrono::steady_clock::now();
            ggml_backend_graph_compute(backend, graph);
            ggml_backend_synchronize(backend);
            t.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - at).count());
        }
        std::sort(t.begin(), t.end());
        *ms = t[t.size() / 2];
    }
    ggml_gallocr_free(alloc);
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    ggml_free(weights);
    return result;
}

// Chroma's 344 modulation rows as the model sends them (one row per matrix) and as one matrix. 0: exact, on the processor.
static std::vector<float> chroma(ggml_backend_t backend, ggml_type type, bool exact, bool together) {
    Flux::ChromaApproximator block;
    String2TensorStorage storage;
    ggml_context* weights = ggml_init({64 * ggml_tensor_overhead(), nullptr, true});
    std::map<std::string, ggml_tensor*> tensors;
    for (const char* a : {"in_proj", "out_proj", "layers.0.in_layer", "layers.1.in_layer", "layers.2.in_layer", "layers.3.in_layer", "layers.4.in_layer",
                          "layers.0.out_layer", "layers.1.out_layer", "layers.2.out_layer", "layers.3.out_layer", "layers.4.out_layer"}) {
        const std::string name = std::string(a) + ".weight";
        const int64_t ne[]     = {5120, 5120};
        storage[name]          = TensorStorage(name, exact ? GGML_TYPE_F32 : type, ne, 2, 0);
    }
    block.init(weights, storage);
    auto x = together ? ggml_new_tensor_3d(weights, GGML_TYPE_F32, 64, 344, 1) : ggml_new_tensor_3d(weights, GGML_TYPE_F32, 64, 1, 344);
    block.get_param_tensors(tensors);
    tensors["x"] = x;
    auto buffer  = ggml_backend_alloc_ctx_tensors(weights, backend);
    unsigned seed = 1;
    for (auto& [name, t] : tensors) {
        std::mt19937 rng(seed++);
        std::normal_distribution<float> normal(0.f, 1.f);
        std::vector<float> v(ggml_nelements(t));
        const bool matrix = storage.count(name) != 0;
        for (float& f : v) f = matrix ? (0.5f + normal(rng)) / std::sqrt(float(t->ne[0])) : name == "x" ? normal(rng) : name.find("norm") != std::string::npos ? 1.f : 0.f;
        if (!matrix) {
            ggml_backend_tensor_set(t, v.data(), 0, ggml_nbytes(t));
            continue;
        }
        std::vector<char> packed(ggml_row_size(type, t->ne[0]) * t->ne[1]);
        ggml_quantize_chunk(type, v.data(), packed.data(), 0, t->ne[1], t->ne[0], nullptr);
        if (exact) ggml_get_type_traits(type)->to_float(packed.data(), v.data(), v.size());
        ggml_backend_tensor_set(t, exact ? static_cast<void*>(v.data()) : packed.data(), 0, ggml_nbytes(t));
    }
    ggml_context* ctx = ggml_init({512 * ggml_tensor_overhead() + ggml_graph_overhead_custom(512, false), nullptr, true});
    auto graph        = ggml_new_graph_custom(ctx, 512, false);
    GGMLRunnerContext runner;
    runner.backend  = backend;
    runner.ggml_ctx = ctx;
    runner.graph    = graph;
    auto out        = block.forward(&runner, x);
    ggml_build_forward_expand(graph, out);
    auto alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    std::vector<float> result;
    if (ggml_gallocr_alloc_graph(alloc, graph) && ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS) {
        result.resize(ggml_nelements(out));
        ggml_backend_tensor_get(out, result.data(), 0, ggml_nbytes(out));
    }
    ggml_gallocr_free(alloc);
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    ggml_free(weights);
    return result;
}

int main(int argc, char** argv) {
    std::vector<std::pair<std::string, Weights>> sets(1);
    sets[0].first = "made-up";
    std::mt19937 rng(1);
    std::normal_distribution<float> normal(0.f, 1.f);
    for (int i = 0; i < 3; i++) {
        auto& w = sets[0].second[std::string(NAMES[i]) + ".weight"];
        w.resize(IN[i] * OUT[i]);
        // Every output adds up many small numbers of one sign.
        for (size_t k = 0; k < w.size(); k++) w[k] = (0.5f + 0.1f * normal(rng)) * ((k / IN[i]) % 2 ? -1.f : 1.f) * 4.f / IN[i];
        sets[0].second[std::string(NAMES[i]) + ".bias"].assign(OUT[i], 0.f);
    }
    if (argc > 1) {
        sets.push_back({"published", {}});
        for (int i = 0; i < 3; i++) {
            for (const char* kind : {".weight", ".bias"}) {
                const std::string name = std::string(NAMES[i]) + kind;
                auto& v                = sets[1].second[name];
                v.resize((std::string(kind) == ".weight" ? IN[i] : 1) * OUT[i]);
                std::ifstream f(std::string(argv[1]) + "/" + name, std::ios::binary);
                if (!f.read(reinterpret_cast<char*>(v.data()), v.size() * sizeof(float))) {
                    std::printf("RESULT cannot read %s\n", name.c_str());
                    return 2;
                }
            }
        }
    }
    if (const char* folder = std::getenv("GGML_FOLDER")) ggml_backend_load_all_from_path(folder);
    ggml_backend_load_all();
    auto cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    auto gpu = ggml_backend_init_by_name("Vulkan0", nullptr);
    if (!gpu) gpu = ggml_backend_init_by_name("MTL0", nullptr);
    if (gpu) {
        sd_ggml_register_extensions(gpu);
        std::printf("RESULT device %s\n", ggml_backend_dev_description(ggml_backend_get_device(gpu)));
    }
    const char* modes[] = {"rows together", "together, 32 bits asked", "single rows"};
    for (auto& [set, values] : sets) {
        for (ggml_type type : {GGML_TYPE_F16, GGML_TYPE_F32, GGML_TYPE_BF16, GGML_TYPE_Q8_0, GGML_TYPE_Q4_K}) {
            for (int rows : {1, 8, 9, 31}) {
                std::vector<float> steps(rows);
                for (int i = 0; i < rows; i++) steps[i] = 960.f - 13.f * i;
                const auto want = run(cpu, type, values, 0, true, steps, nullptr);
                for (auto backend : {cpu, gpu}) {
                    if (!backend || (backend == cpu && rows == 8)) continue;
                    for (int mode = 0; mode < 3; mode++) {
                        double ms      = 0;
                        const auto got = run(backend, type, values, mode, false, steps, backend == gpu ? &ms : nullptr);
                        double num = 0, den = 0, dot = 0;
                        for (size_t i = 0; i < want.size() && got.size() == want.size(); i++) {
                            num += double(got[i] - want[i]) * (got[i] - want[i]);
                            den += double(want[i]) * want[i];
                            dot += double(want[i]) * got[i];
                        }
                        std::printf("RESULT %-9s %-9s %-5s %2d rows  %-24s error %.2e gain %+.2e  %.2f ms\n", backend == cpu ? "processor" : "GPU", set.c_str(), ggml_type_name(type), rows,
                                    modes[mode], got.size() == want.size() ? std::sqrt(num / den) : INFINITY, got.size() == want.size() ? dot / den - 1 : INFINITY, ms);
                        std::fflush(stdout);
                    }
                }
            }
        }
    }
    for (ggml_type type : {GGML_TYPE_F16, GGML_TYPE_Q8_0}) {
        const auto want = chroma(cpu, type, true, true);
        for (auto backend : {cpu, gpu}) {
            for (int together = 0; backend && together < 2; together++) {
                const auto got = chroma(backend, type, false, together);
                double num = 0, den = 0, dot = 0;
                for (size_t i = 0; i < want.size() && got.size() == want.size(); i++) {
                    num += double(got[i] - want[i]) * (got[i] - want[i]);
                    den += double(want[i]) * want[i];
                    dot += double(want[i]) * got[i];
                }
                std::printf("RESULT %-9s Chroma %-5s 344 rows  %-24s error %.2e gain %+.2e\n", backend == cpu ? "processor" : "GPU", ggml_type_name(type), together ? "one matrix" : "as the model sends them",
                            std::sqrt(num / den), dot / den - 1);
                std::fflush(stdout);
            }
        }
    }
    return 0;
}
