# patch_probe.py common.cpp : the operator test's own compare loop with probes around the processor's product (env PROBE=MODE)
import sys
p = sys.argv[1]; s = open(p).read(); a = "    const bool cmp_ok = ggml_backend_compare_graph_backend(backend1, backend2, gf, callback, &ud,"
assert s.count(a) == 1
s = s.replace(a, "    const bool cmp_ok = (getenv(\"PROBE\") && !run_whole_graph()) ? probe_compare(backend1, backend2, gf, callback, &ud) : ggml_backend_compare_graph_backend(backend1, backend2, gf, callback, &ud,")
f = r'''
#include <thread>
#include <chrono>
#include "ggml-impl.h"
// modes: 0 as the library does it | 1 wait after the inputs are copied | 2 wait after the card's product | 3 processor before the card | 4 the result memory is filled with 7 before the processor starts |
// 5 the processor's result memory is not copied from the card | 6 processor twice, the second time counts | 7 one processor thread | 8 four processor threads
static void probe_say(const char * what, const float * f, const std::vector<float> & w, const std::vector<float> & old, size_t M) {
    size_t n = 0, first = 0, last = 0, seven = 0, same_old = 0; std::string v;
    for (size_t i = 0; i < w.size(); i++) if (std::fabs(f[i] - w[i]) > 1e-5f*(1 + std::fabs(w[i]))) { if (!n) first = i; last = i; n++; seven += f[i] == 7.0f; same_old += f[i] == old[i]; if (n <= 48) { char b[64]; snprintf(b, sizeof b, " %.6g/%.6g", f[i], w[i]); v += b; } }
    printf("PROBE %s: wrong %zu of %zu, index %zu to %zu, column %zu to %zu, still 7: %zu, as before the product: %zu, got/right:%s\n", what, n, w.size(), first, last, first/M, last/M, seven, same_old, v.c_str());
}
// ggml_graph_view() of one node, which the published library does not export
static ggml_cgraph probe_view(ggml_cgraph * g, int i) { ggml_cgraph v = *g; v.size = 0; v.n_nodes = 1; v.n_leafs = 0; v.nodes = g->nodes + i; v.leafs = nullptr; v.grads = nullptr; v.grad_accs = nullptr; v.uid = 0; return v; }
static bool probe_compare(ggml_backend_t b1, ggml_backend_t b2, ggml_cgraph * g1, ggml_backend_eval_callback cb, void * ud) {
    static const int mode = atoi(getenv("PROBE")); auto wait = [] { std::this_thread::sleep_for(std::chrono::milliseconds(50)); };
    struct ggml_backend_graph_copy c = ggml_backend_graph_copy(b2, g1); if (!c.buffer) return false;
    if (mode == 7 || mode == 8) { auto fn = (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(ggml_backend_get_device(b2)), "ggml_backend_set_n_threads"); if (fn) fn(b2, mode == 7 ? 1 : 4); }
    if (mode == 1) wait();
    for (int i = 0; i < ggml_graph_n_nodes(g1); i++) {
        ggml_tensor * t1 = ggml_graph_node(g1, i), * t2 = ggml_graph_node(c.graph, i); ggml_cgraph v1 = probe_view(g1, i), v2 = probe_view(c.graph, i);
        const bool look = t2->op == GGML_OP_MUL_MAT && t2->type == GGML_TYPE_F32 && t2->src[0]->type == GGML_TYPE_F32 && t2->src[1]->type == GGML_TYPE_F32 && t2->src[0]->ne[0] == 1 && ggml_nelements(t2) == t2->ne[0]*t2->ne[1];
        std::vector<float> xs, ys, old, w; const size_t M = t2->ne[0]; float * d = (float *) t2->data;
        auto snap = [&] { xs.assign((float *) t2->src[0]->data, (float *) t2->src[0]->data + M); ys.assign((float *) t2->src[1]->data, (float *) t2->src[1]->data + t2->ne[1]); };
        if (mode != 3) ggml_backend_graph_compute(b1, &v1);
        if (mode == 2) wait();
        if (look) { snap(); if (mode == 4) for (size_t k = 0; k < (size_t) ggml_nelements(t2); k++) d[k] = 7.0f; if (mode == 5) memset(d, 0, ggml_nbytes(t2)); old.assign(d, d + ggml_nelements(t2)); }
        ggml_backend_graph_compute(b2, &v2);
        if (mode == 6) ggml_backend_graph_compute(b2, &v2);
        if (look) {
            std::vector<float> now(d, d + ggml_nelements(t2)), x0 = xs, y0 = ys; w.resize(now.size()); for (size_t k = 0; k < w.size(); k++) w[k] = x0[k % M]*y0[k / M];
            printf("PROBE m %zu n %d result at %p, inputs at %p %p\n", M, (int) t2->ne[1], (void *) d, t2->src[0]->data, t2->src[1]->data);
            probe_say("right after the product", now.data(), w, old, M); snap(); size_t dx = 0, dy = 0; for (size_t k = 0; k < xs.size(); k++) dx += xs[k] != x0[k]; for (size_t k = 0; k < ys.size(); k++) dy += ys[k] != y0[k];
            wait(); std::vector<float> later(d, d + ggml_nelements(t2)); size_t moved = 0; for (size_t k = 0; k < now.size(); k++) moved += now[k] != later[k];
            printf("PROBE inputs changed during the product: %zu %zu, result changed in the 50 ms after: %zu\n", dx, dy, moved);
            if (moved) probe_say("50 ms later", later.data(), w, old, M);
        }
        if (mode == 3) ggml_backend_graph_compute(b1, &v1);
        if (ggml_is_view_op(t1->op)) continue;
        if (!cb(i, t1, t2, ud)) break;
    }
    ggml_backend_graph_copy_free(c); return true;
}
'''
i = s.index("#include <vector>\n") + len("#include <vector>\n"); s = s[:i] + f + s[i:]; open(p, "w").write(s)
