// test_mmid_route.cpp (o1 r187, row 259): MUL_MAT_ID on CPU_REPACK weights, three numerics views.
//   mmid  : the op as built (stock gemv, or the GGML_CPU_REPACK_MMID_GEMM route when the env is set)
//   dense : per expert, the repacked dense MUL_MAT of that expert's routed rows in mmid order
//           (repack's own gemm: ggml_quantize_mat_t activations, 4/16-row gemm, gemv tail)
//   ref   : f64 dot of dequantized weights and f32 activations (sanity only)
// Usage: test_mmid_route OUTDIR NTHREADS
// Writes OUTDIR/<case>.mmid.bin, OUTDIR/<case>.dense.bin, OUTDIR/<case>.ids.bin and one JSON line per case on stdout.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <random>
#include <string>
#include <vector>

static ggml_backend_buffer_type_t find_repack_buft() {
    ggml_backend_reg_t reg = ggml_backend_cpu_reg();
    ggml_backend_dev_t dev = ggml_backend_reg_dev_get(reg, 0);
    auto fn = (ggml_backend_dev_get_extra_bufts_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_get_extra_bufts");
    if (!fn) return nullptr;
    for (ggml_backend_buffer_type_t * p = fn(dev); p && *p; ++p) {
        if (strstr(ggml_backend_buft_name(*p), "REPACK")) return *p;
    }
    return nullptr;
}

static void write_file(const std::string & path, const void * data, size_t n) {
    FILE * f = fopen(path.c_str(), "wb");
    if (!f) { perror(path.c_str()); exit(2); }
    fwrite(data, 1, n, f);
    fclose(f);
}

struct case_t {
    ggml_type type;
    int K, N, E, n_used, T;
    bool per_slot_src1;  // src1 [K, n_used, T] (down proj) instead of [K, 1, T] (gate/up)
    bool skew;           // expert 0 routed for every token
};

int main(int argc, char ** argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s OUTDIR NTHREADS\n", argv[0]); return 1; }
    const std::string outdir = argv[1];
    const int nth = atoi(argv[2]);

    ggml_backend_t cpu = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(cpu, nth);
    ggml_backend_buffer_type_t rbuft = find_repack_buft();
    if (!rbuft) { fprintf(stderr, "no CPU_REPACK buffer type\n"); return 1; }

    std::vector<case_t> cases;
    const ggml_type types[] = { GGML_TYPE_Q4_0, GGML_TYPE_Q4_K, GGML_TYPE_IQ4_NL, GGML_TYPE_MXFP4, GGML_TYPE_Q2_K };
    const int Ts[] = { 1, 3, 8, 9, 13, 37, 128, 300 };
    for (ggml_type ty : types) {
        for (int T : Ts) {
            for (int ps = 0; ps < 2; ++ps) {
                for (int sk = 0; sk < 2; ++sk) {
                    cases.push_back({ ty, 512, 256, 16, 4, T, ps == 1, sk == 1 });
                }
            }
        }
        cases.push_back({ ty, 1024, 512, 8, 2, 200, false, false });  // wider K, few experts (many rows per expert)
    }

    int n_fail_ref = 0;
    for (size_t ci = 0; ci < cases.size(); ++ci) {
        const case_t & c = cases[ci];
        std::mt19937 rng(1234 + (uint32_t) ci);
        std::normal_distribution<float> nd(0.0f, 1.0f);

        // weights: quantize random f32 [E][N][K]
        const size_t n_w = (size_t) c.K * c.N * c.E;
        std::vector<float> wf(n_w);
        for (auto & v : wf) v = nd(rng) * 0.05f;
        const size_t row_sz = ggml_row_size(c.type, c.K);
        std::vector<uint8_t> wq(row_sz * c.N * c.E);
        ggml_quantize_chunk(c.type, wf.data(), wq.data(), 0, (int64_t) c.N * c.E, c.K, nullptr);
        // dequantized weights for the f64 ref
        std::vector<float> wd(n_w);
        ggml_get_type_traits(c.type)->to_float(wq.data(), wd.data(), (int64_t) n_w);

        const int ne11 = c.per_slot_src1 ? c.n_used : 1;
        std::vector<float> xf((size_t) c.K * ne11 * c.T);
        for (auto & v : xf) v = nd(rng);
        // a few outliers so q8 scales differ by row
        for (int i = 0; i < c.T * ne11; ++i) xf[(size_t) i * c.K + (rng() % c.K)] *= 8.0f;

        std::vector<int32_t> ids((size_t) c.n_used * c.T);
        for (int t = 0; t < c.T; ++t) {
            std::vector<int> perm(c.E);
            for (int e = 0; e < c.E; ++e) perm[e] = e;
            std::shuffle(perm.begin(), perm.end(), rng);
            if (c.skew) {  // force expert 0 into slot (t % n_used)
                for (int e = 0; e < c.E; ++e) if (perm[e] == 0) { std::swap(perm[e], perm[t % c.n_used]); break; }
            }
            for (int s = 0; s < c.n_used; ++s) ids[(size_t) t * c.n_used + s] = perm[s];
        }

        // ---- weights in the repack buffer (3D for mmid, 2D per expert for dense)
        ggml_init_params wp = { ggml_tensor_overhead() * (c.E + 4), nullptr, true };
        ggml_context * cw = ggml_init(wp);
        ggml_tensor * as = ggml_new_tensor_3d(cw, c.type, c.K, c.N, c.E);
        std::vector<ggml_tensor *> we(c.E);
        for (int e = 0; e < c.E; ++e) we[e] = ggml_new_tensor_2d(cw, c.type, c.K, c.N);
        ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors_from_buft(cw, rbuft);
        const bool repacked = as->extra != nullptr;  // set by the repack buffer's init_tensor at alloc
        if (!repacked) {  // type not repacked on this ISA (e.g. q2_K without AVX-512): Studio never places it in CPU_REPACK
            fflush(stdout); printf("{\"case_skip\":\"%s T%d\",\"repacked\":false}\n", ggml_type_name(c.type), c.T);
            ggml_backend_buffer_free(wbuf);
            ggml_free(cw);
            continue;
        }
        ggml_backend_tensor_set(as, wq.data(), 0, wq.size());
        for (int e = 0; e < c.E; ++e) ggml_backend_tensor_set(we[e], wq.data() + (size_t) e * row_sz * c.N, 0, row_sz * c.N);

        // ---- mmid graph
        ggml_init_params ap = { ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true };
        ggml_context * ca = ggml_init(ap);
        ggml_tensor * b = ggml_new_tensor_3d(ca, GGML_TYPE_F32, c.K, ne11, c.T);
        ggml_tensor * idt = ggml_new_tensor_2d(ca, GGML_TYPE_I32, c.n_used, c.T);
        ggml_tensor * out = ggml_mul_mat_id(ca, as, b, idt);
        ggml_backend_buffer_t abuf = ggml_backend_alloc_ctx_tensors(ca, cpu);
        ggml_backend_tensor_set(b, xf.data(), 0, xf.size() * sizeof(float));
        ggml_backend_tensor_set(idt, ids.data(), 0, ids.size() * sizeof(int32_t));
        ggml_cgraph * gf = ggml_new_graph(ca);
        ggml_build_forward_expand(gf, out);
        ggml_backend_graph_compute(cpu, gf);
        std::vector<float> o_mmid((size_t) c.N * c.n_used * c.T);
        ggml_backend_tensor_get(out, o_mmid.data(), 0, o_mmid.size() * sizeof(float));

        // ---- dense per expert, rows in mmid grouping order (token-major, then slot)
        std::vector<float> o_dense(o_mmid.size(), NAN);
        for (int e = 0; e < c.E; ++e) {
            std::vector<std::pair<int, int>> rows;  // (slot, token)
            for (int t = 0; t < c.T; ++t)
                for (int s = 0; s < c.n_used; ++s)
                    if (ids[(size_t) t * c.n_used + s] == e) rows.push_back({ s, t });
            if (rows.empty()) continue;
            const int m = (int) rows.size();
            std::vector<float> xe((size_t) c.K * m);
            for (int r = 0; r < m; ++r) {
                const int i11 = rows[r].first % ne11;
                memcpy(&xe[(size_t) r * c.K], &xf[((size_t) rows[r].second * ne11 + i11) * c.K], c.K * sizeof(float));
            }
            ggml_init_params dp = { ggml_tensor_overhead() * 8 + ggml_graph_overhead(), nullptr, true };
            ggml_context * cd = ggml_init(dp);
            ggml_tensor * xd = ggml_new_tensor_2d(cd, GGML_TYPE_F32, c.K, m);
            ggml_tensor * od = ggml_mul_mat(cd, we[e], xd);
            ggml_backend_buffer_t dbuf = ggml_backend_alloc_ctx_tensors(cd, cpu);
            ggml_backend_tensor_set(xd, xe.data(), 0, xe.size() * sizeof(float));
            ggml_cgraph * gd = ggml_new_graph(cd);
            ggml_build_forward_expand(gd, od);
            ggml_backend_graph_compute(cpu, gd);
            std::vector<float> res((size_t) c.N * m);
            ggml_backend_tensor_get(od, res.data(), 0, res.size() * sizeof(float));
            for (int r = 0; r < m; ++r) {
                const int s = rows[r].first, t = rows[r].second;
                memcpy(&o_dense[((size_t) t * c.n_used + s) * c.N], &res[(size_t) r * c.N], c.N * sizeof(float));
            }
            ggml_backend_buffer_free(dbuf);
            ggml_free(cd);
        }

        // ---- f64 ref, max relative error of mmid vs ref
        double max_rel = 0.0;
        for (int t = 0; t < c.T; ++t) {
            for (int s = 0; s < c.n_used; ++s) {
                const int e = ids[(size_t) t * c.n_used + s];
                const float * x = &xf[((size_t) t * ne11 + (s % ne11)) * c.K];
                double nrm = 0.0, err = 0.0;
                for (int n = 0; n < c.N; ++n) {
                    const float * w = &wd[((size_t) e * c.N + n) * c.K];
                    double acc = 0.0;
                    for (int k = 0; k < c.K; ++k) acc += (double) w[k] * x[k];
                    const double got = o_mmid[((size_t) t * c.n_used + s) * c.N + n];
                    nrm += acc * acc;
                    err += (got - acc) * (got - acc);
                }
                const double rel = std::sqrt(err / (nrm + 1e-30));
                if (rel > max_rel) max_rel = rel;
            }
        }
        if (!(max_rel < 0.08)) n_fail_ref++;

        char name[160];
        snprintf(name, sizeof(name), "%s_K%d_N%d_E%d_u%d_T%d_%s_%s", ggml_type_name(c.type), c.K, c.N, c.E, c.n_used, c.T,
                 c.per_slot_src1 ? "slot" : "bcast", c.skew ? "skew" : "unif");
        write_file(outdir + "/" + name + ".mmid.bin", o_mmid.data(), o_mmid.size() * sizeof(float));
        write_file(outdir + "/" + name + ".dense.bin", o_dense.data(), o_dense.size() * sizeof(float));
        write_file(outdir + "/" + name + ".ids.bin", ids.data(), ids.size() * sizeof(int32_t));
        printf("{\"case\":\"%s\",\"type\":\"%s\",\"N\":%d,\"E\":%d,\"n_used\":%d,\"T\":%d,\"repacked\":%s,\"max_rel_vs_f64\":%.5f}\n", name,
               ggml_type_name(c.type), c.N, c.E, c.n_used, c.T, repacked ? "true" : "false", max_rel);

        ggml_backend_buffer_free(abuf);
        ggml_free(ca);
        ggml_backend_buffer_free(wbuf);
        ggml_free(cw);
    }
    fprintf(stderr, "cases %zu, ref failures %d\n", cases.size(), n_fail_ref);
    ggml_backend_free(cpu);
    return n_fail_ref == 0 ? 0 : 3;
}
