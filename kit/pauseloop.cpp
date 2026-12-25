// Runs the same tokens through a model again and again, with a pause before kernels, and compares bits with the most common result.
// args: LIBDIR MODEL MODE(whole|ops|all) GAP_US PASSES N_PROMPT N_DECODE NGL SECONDS [OPS,comma]
//  whole: normal graphs (fusions and all), pause before every llama_decode, compares the logits
//  ops:   pause directly before every node whose op is in OPS, compares that node's own output (and the output of what ran before it)
//  picwhole / picops: the same for the picture encoder in $MMPROJ, three picture sizes in turns; whole compares the embeddings
//  all:   pause before every node, compares every node
#include "llama.h"
#include "ggml-backend.h"
#include "mtmd.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <thread>
#include <vector>
using clk = std::chrono::steady_clock;
static uint64_t hash(const uint8_t * p, size_t n) {
    uint64_t a = 1469598103934665603ull, b = 0x9e3779b97f4a7c15ull, x, y; size_t i = 0;
    for (; i + 16 <= n; i += 16) { memcpy(&x, p + i, 8); memcpy(&y, p + i + 8, 8); a = (a ^ x) * 0x100000001b3ull; a ^= a >> 29; b = (b ^ y) * 0xff51afd7ed558ccdull; b ^= b >> 32; }
    for (; i < n; i++) a = (a ^ p[i]) * 0x100000001b3ull;
    return a ^ (b * 31);
}
struct Node { std::string cls, name; ggml_type type; std::vector<uint8_t> ref; std::vector<uint64_t> h; std::vector<std::string> diff; };
struct State {
    std::string mode; std::vector<std::string> ops; int gap = 0; bool learn = true, broken = false;
    std::vector<std::string> kinds;           // op of the ask-th node, learned in pass 0
    size_t ask = 0, done = 0; std::vector<char> need; std::vector<Node> nodes; size_t ref_bytes = 0; std::vector<uint8_t> buf;
} S;
static bool is_view(const ggml_tensor * t) { return t->op == GGML_OP_NONE || t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE; }
static bool want(const std::string & o) { return std::find(S.ops.begin(), S.ops.end(), o) != S.ops.end(); }
static void nap() { if (S.gap > 0) std::this_thread::sleep_for(std::chrono::microseconds(S.gap)); }
static std::string describe(const Node & n, const uint8_t * p, size_t sz) {
    char s[400]; size_t bad = 0, first = 0, last = 0, zero = 0; double worst = 0;
    if (n.ref.size() != sz) return "no reference kept";
    if (n.type == GGML_TYPE_F32) {
        const float * a = (const float *) p, * r = (const float *) n.ref.data(); float ea = 0, er = 0;
        for (size_t i = 0; i < sz/4; i++) if (memcmp(a + i, r + i, 4)) { if (!bad++) { first = i; ea = a[i]; er = r[i]; } last = i; zero += a[i] == 0; worst = std::max(worst, (double) std::abs(a[i] - r[i])); }
        snprintf(s, sizeof s, "wrong %zu of %zu, first %zu last %zu, zeros %zu, largest difference %g, first value %g instead of %g", bad, sz/4, first, last, zero, worst, ea, er);
    } else {
        for (size_t i = 0; i < sz; i++) if (p[i] != n.ref[i]) { if (!bad++) first = i; last = i; }
        snprintf(s, sizeof s, "wrong %zu of %zu bytes, first %zu last %zu", bad, sz, first, last);
    }
    return s;
}
static void keep(size_t k, const std::string & cls, const char * name, ggml_type type, const uint8_t * p, size_t sz) {
    if (k == S.nodes.size()) S.nodes.push_back({cls, name, type, {}, {}, {}});
    if (k > S.nodes.size() || S.nodes[k].name != name) { S.broken = true; return; }
    Node & n = S.nodes[k];
    static const int plant = getenv("PLANT") ? atoi(getenv("PLANT")) : -1;   // self test: one wrong bit in node PLANT of the third pass must be found
    if (plant == (int) k && n.h.size() == 2) ((uint8_t *) p)[sz/2] ^= 4;
    const uint64_t h = hash(p, sz);
    if (n.h.empty() && S.ref_bytes + sz < (size_t) 3 << 30) { n.ref.assign(p, p + sz); S.ref_bytes += sz; }
    if (!n.h.empty() && h != n.h[0] && n.diff.size() < 6) n.diff.push_back(describe(n, p, sz));
    n.h.push_back(h);
}
static bool cb(ggml_tensor * t, bool ask, void *) {
    if (ask) {
        const size_t i = S.ask++;
        if (S.learn) { S.kinds.push_back(is_view(t) ? "" : ggml_op_name(t->op)); return !is_view(t); }
        return i < S.need.size() && S.need[i];
    }
    if (is_view(t)) return true;
    const size_t sz = ggml_nbytes(t); if (S.buf.size() < sz) S.buf.resize(sz);
    ggml_backend_tensor_get(t, S.buf.data(), 0, sz);
    if (!S.learn) {
        const ggml_tensor * a = t->src[0]; char c[200];
        const long long rows = t->op == GGML_OP_MUL_MAT || t->op == GGML_OP_MUL_MAT_ID ? t->src[1]->ne[1] * (long long) t->src[1]->ne[2] : t->op == GGML_OP_FLASH_ATTN_EXT ? t->src[0]->ne[1] : t->ne[1];
        snprintf(c, sizeof c, "%s %s d%lld %s", ggml_op_name(t->op), a ? ggml_type_name(t->op == GGML_OP_FLASH_ATTN_EXT ? t->src[1]->type : a->type) : "-", t->op == GGML_OP_FLASH_ATTN_EXT ? (long long) t->src[0]->ne[0] : 0ll, rows > 8 ? "prompt" : "writing");
        keep(S.done++, c, t->name, t->type, S.buf.data(), sz);
    }
    if (S.learn || S.mode == "all" || (S.ask - 1 < S.need.size() && S.need[S.ask - 1] == 2)) nap();
    return true;
}
int main(int argc, char ** argv) {
    if (argc < 10) { fprintf(stderr, "args\n"); return 2; }
    const char * dir = argv[1]; S.mode = argv[3]; const bool pic = S.mode.rfind("pic", 0) == 0; if (pic) S.mode = S.mode.substr(3); const int gap = S.gap = atoi(argv[4]); const int passes = atoi(argv[5]), np = atoi(argv[6]), nd = atoi(argv[7]), ngl = atoi(argv[8]); const double limit = atof(argv[9]);
    if (argc > 10) { std::string s = argv[10]; size_t p; while ((p = s.find(',')) != std::string::npos) { S.ops.push_back(s.substr(0, p)); s.erase(0, p + 1); } S.ops.push_back(s); }
    llama_log_set([](ggml_log_level l, const char * m, void *) { if (l >= GGML_LOG_LEVEL_WARN || strstr(m, "offloaded") || strstr(m, "ROCm") || strstr(m, "HIP")) fputs(m, stderr); }, nullptr);
    ggml_backend_load_all_from_path(dir); llama_backend_init();
    llama_model_params mp = llama_model_default_params(); mp.n_gpu_layers = pic ? 0 : ngl;
    llama_model * model = llama_model_load_from_file(argv[2], mp); if (!model) return 3;
    llama_context_params cp = llama_context_default_params(); cp.n_ctx = std::max(1024, np + nd + 64); cp.n_batch = cp.n_ubatch = 512; cp.n_threads = cp.n_threads_batch = 4;
    if (!pic && S.mode != "whole") { cp.cb_eval = cb; }
    llama_context * ctx = llama_init_from_model(model, cp); if (!ctx) return 4;
    const llama_vocab * vocab = llama_model_get_vocab(model); const int nv = llama_vocab_n_tokens(vocab);
    std::vector<llama_token> tok; const char * text = "The river rises in the hills above the town and turns south past the old mill, where three roads meet. In spring the water covers the meadow; by autumn a child can cross it on foot. ";
    { std::string s; while (tok.size() < (size_t) (np + nd)) { s += text; tok.resize(s.size() + 8); int n = llama_tokenize(vocab, s.c_str(), (int) s.size(), tok.data(), (int) tok.size(), true, false); tok.resize(n > 0 ? n : 0); } }
    size_t k = 0; const auto t0 = clk::now(); int done = 0;
    auto step = [&](llama_token * p, int n, int what) {
        S.ask = 0; if (S.mode == "whole") nap();
        if (llama_decode(ctx, llama_batch_get_one(p, n))) { fprintf(stderr, "decode failed\n"); exit(5); }
        const float * l = llama_get_logits_ith(ctx, -1);
        if (getenv("DUMP") && done < 3) { std::vector<int> id(nv); for (int i = 0; i < nv; i++) id[i] = i; std::partial_sort(id.begin(), id.begin() + 3, id.end(), [&](int x, int y) { return l[x] > l[y]; }); double z = 0; for (int i = 0; i < nv; i++) z += std::exp((double) l[i] - l[id[0]]); printf("DUMP pass %d step %d top", done, what); for (int i = 0; i < 3; i++) printf(" (%d, %.6f)", id[i], l[id[i]] - l[id[0]] - std::log(z)); printf("\n"); }
        if (S.mode == "whole") { char c[32]; snprintf(c, sizeof c, "logits %d", what); keep(k++, what < 0 ? "logits after the prompt" : "logits of a written token", c, GGML_TYPE_F32, (const uint8_t *) l, (size_t) nv * 4); }
    };
    // graphs of prompt and writing differ: learn both first
    std::vector<char> need_p, need_d; auto learn = [&](std::vector<char> & out) {
        out.assign(S.kinds.size(), 0);
        for (size_t i = 0; i < S.kinds.size(); i++) { const bool run = !S.kinds[i].empty();
            if (S.mode == "all") { out[i] = run; continue; }
            if (run && want(S.kinds[i])) { if (!out[i]) out[i] = 1; for (size_t j = i; j-- > 0;) if (!S.kinds[j].empty()) { out[j] = 2; break; } } }
        S.kinds.clear(); };
    if (!pic && S.mode != "whole") { done = 9; S.gap = 0; llama_memory_clear(llama_get_memory(ctx), true); step(tok.data(), np, -1); learn(need_p); step(tok.data() + np, 1, 0); learn(need_d); S.learn = false; S.gap = gap; done = 0;
        fprintf(stderr, "nodes with a pause: prompt %d, one token %d\n", (int) (need_p.size() - std::count(need_p.begin(), need_p.end(), 0)), (int) (need_d.size() - std::count(need_d.begin(), need_d.end(), 0))); }
    if (!pic) for (; done < passes && std::chrono::duration<double>(clk::now() - t0).count() < limit; done++) {
        k = 0; S.done = 0; llama_memory_clear(llama_get_memory(ctx), !getenv("KEEPDATA")); S.need = need_p; step(tok.data(), np, -1); S.need = need_d;
        for (int i = 0; i < nd; i++) step(tok.data() + np + i, 1, i);
        if (S.broken) { printf("BROKEN: the graph changed between passes\n"); return 6; }
    }
    if (pic) {
        mtmd_context_params vp = mtmd_context_params_default(); vp.use_gpu = ngl > 0; vp.warmup = false; vp.print_timings = false; if (S.mode != "whole") { vp.cb_eval = cb; }
        mtmd_context * mc = mtmd_init_from_file(getenv("MMPROJ"), model, vp); if (!mc) return 7;
        struct Pic { mtmd_input_chunks * ch; const mtmd_input_chunk * c; std::vector<char> need; }; std::vector<Pic> pics;
        for (auto wh : std::vector<std::pair<int,int>>{{768, 768}, {960, 640}, {448, 672}}) {
            std::vector<unsigned char> px((size_t) wh.first*wh.second*3); uint32_t r = 7; for (int y = 0; y < wh.second; y++) for (int x = 0; x < wh.first; x++) for (int c = 0; c < 3; c++) { r = r*1664525 + 1013904223; px[((size_t) y*wh.first + x)*3 + c] = (unsigned char) (((x*(c + 1)/3 + y*2/(c + 2)) & 191) + (r >> 26)); }
            mtmd_bitmap * bm = mtmd_bitmap_init(wh.first, wh.second, px.data()); std::string t = std::string(mtmd_default_marker()) + "x"; mtmd_input_text it = {t.c_str(), t.size(), true, true}; const mtmd_bitmap * one[1] = {bm};
            Pic p{mtmd_input_chunks_init(), nullptr, {}}; if (mtmd_tokenize(mc, p.ch, &it, one, 1)) return 8;
            for (size_t i = 0; i < mtmd_input_chunks_size(p.ch); i++) { auto * c = mtmd_input_chunks_get(p.ch, i); if (mtmd_input_chunk_get_type(c) == MTMD_INPUT_CHUNK_TYPE_IMAGE) { p.c = c; break; } }
            if (!p.c) return 9; pics.push_back(p); mtmd_bitmap_free(bm);
        }
        auto enc = [&](Pic & p) { S.ask = 0; if (S.mode == "whole") nap(); if (mtmd_encode_chunk(mc, p.c)) { fprintf(stderr, "encode failed\n"); exit(10); } };
        if (S.mode != "whole") { S.learn = true; S.gap = 0; for (auto & p : pics) { enc(p); learn(p.need); } S.learn = false; S.gap = gap; fprintf(stderr, "picture nodes with a pause: %d\n", (int) (pics[0].need.size() - std::count(pics[0].need.begin(), pics[0].need.end(), 0))); }
        const auto t1 = clk::now();
        for (; done < passes && std::chrono::duration<double>(clk::now() - t1).count() < limit; done++) {
            k = 0; S.done = 0; int j = 0;
            for (auto & p : pics) { S.need = p.need; enc(p); if (S.mode == "whole") { std::string nm = "picture " + std::to_string(j++); keep(k++, "picture embeddings", nm.c_str(), GGML_TYPE_F32, (const uint8_t *) mtmd_get_output_embd(mc), mtmd_input_chunk_get_n_tokens(p.c)*(size_t) llama_model_n_embd_inp(model)*4); } }
            if (S.broken) { printf("BROKEN: the graph changed between passes\n"); return 6; }
        }
        mtmd_free(mc);
    }
    // most common result per node; only the FIRST wrong node of a pass is counted as a fault, later ones inherit it
    struct C { long rounds = 0, wrong = 0; std::vector<std::string> ex; }; std::map<std::string, C> by; std::vector<int> firstbad(done, -1); std::vector<uint64_t> ref; long refbad = 0;
    for (auto & n : S.nodes) { std::map<uint64_t, int> c; for (auto h : n.h) c[h]++; auto b = std::max_element(c.begin(), c.end(), [](auto & x, auto & y) { return x.second < y.second; }); ref.push_back(b->first); refbad += b->first != n.h[0]; }
    int bad = 0; long any = 0;
    for (int p = 0; p < done; p++) for (size_t i = 0; i < S.nodes.size(); i++) if (S.nodes[i].h[p] != ref[i]) { any++; if (firstbad[p] < 0) { firstbad[p] = (int) i; bad++; } }
    for (size_t i = 0; i < S.nodes.size(); i++) { auto & c = by[S.nodes[i].cls]; c.rounds += done; }
    for (int p = 0; p < done; p++) if (firstbad[p] >= 0) { auto & n = S.nodes[firstbad[p]]; auto & c = by[n.cls]; c.wrong++; if (c.ex.size() < 5) c.ex.push_back("pass " + std::to_string(p) + " node " + std::to_string(firstbad[p]) + " " + n.name + ": " + (n.diff.empty() ? "" : n.diff[0])); }
    printf("RESULT mode %s gap_us %d passes %d nodes %zu seconds %.0f wrong_passes %d wrong_nodes %ld reference_replaced %ld\n", argv[3], gap, done, S.nodes.size(), std::chrono::duration<double>(clk::now() - t0).count(), bad, any, refbad);
    for (auto & c : by) { printf("  CLASS %-55s rounds %8ld first_wrong %ld\n", c.first.c_str(), c.second.rounds, c.second.wrong); for (auto & e : c.second.ex) printf("      %s\n", e.c_str()); }
    fflush(stdout); llama_free(ctx); llama_model_free(model); return 0;
}
