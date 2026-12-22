// faprobe TEXT_GGUF MMPROJ RGB W H OUT_PREFIX DEVICE ARMS
// Runs a picture encoder of a published build and looks at every masked flash attention node:
// compares that result with a double precision one, and can put another result in its place.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "llama.h"
#include "mtmd.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <thread>
#include <vector>
typedef std::vector<float> vf; typedef std::vector<uint8_t> vb;
struct Op { int d, n, h; vf q; std::vector<ggml_fp16_t> k, v, m; float scale; };   // q [d,h,n]; k, v [d,n,h]; m [n,n] or empty
static std::vector<std::pair<int,int>> groups(const Op & o) {                       // block sizes along the diagonal: {length, count}
    std::vector<std::pair<int,int>> g; if (o.m.empty()) { g.push_back({o.n, 1}); return g; }
    for (int s = 0; s < o.n;) { int e = s; while (e < o.n && ggml_fp16_to_fp32(o.m[(size_t) s*o.n + e]) == 0.0f) e++; if (e == s) { printf("bad mask\n"); exit(1); }
        if (g.empty() || g.back().first != e - s) g.push_back({e - s, 0}); g.back().second++; s = e; }
    return g;
}
static vf exact(const Op & o) {
    vf out((size_t) o.d*o.h*o.n); vf k(o.k.size()), v(o.v.size()); ggml_fp16_to_fp32_row(o.k.data(), k.data(), k.size()); ggml_fp16_to_fp32_row(o.v.data(), v.data(), v.size());
    std::vector<std::pair<int,int>> blk; int s = 0; for (auto & g : groups(o)) for (int i = 0; i < g.second; i++) { blk.push_back({s, s + g.first}); s += g.first; }
    std::vector<std::thread> th; int nt = std::max(1, std::min(32, atoi(getenv("FA_THREADS") ? getenv("FA_THREADS") : "4")));
    for (int t = 0; t < nt; t++) th.emplace_back([&, t] {
        std::vector<double> p(o.n), a(o.d);
        for (int j = t; j < o.n; j += nt) { auto b = *std::find_if(blk.begin(), blk.end(), [&](auto & x) { return j < x.second; });
            for (int h = 0; h < o.h; h++) { const float * q = &o.q[((size_t) j*o.h + h)*o.d]; double mx = -1e300, sum = 0;
                for (int i = b.first; i < b.second; i++) { const float * kk = &k[((size_t) h*o.n + i)*o.d]; double x = 0; for (int c = 0; c < o.d; c++) x += (double) q[c]*kk[c]; p[i] = x*o.scale; mx = std::max(mx, p[i]); }
                std::fill(a.begin(), a.end(), 0.0);
                for (int i = b.first; i < b.second; i++) { double w = std::exp(p[i] - mx); sum += w; const float * vv = &v[((size_t) h*o.n + i)*o.d]; for (int c = 0; c < o.d; c++) a[c] += w*vv[c]; }
                for (int c = 0; c < o.d; c++) out[((size_t) j*o.h + h)*o.d + c] = (float) (a[c]/sum); } } });
    for (auto & x : th) x.join();
    return out;
}
// one flash attention per block size, blocks as batch; with_mask adds a mask of zeros, dense uses the full mask
static vf ggml_fa(ggml_backend_t be, const Op & o, bool dense, bool with_mask) {
    vf out((size_t) o.d*o.h*o.n); int s = 0; std::vector<std::pair<int,int>> gs = dense ? std::vector<std::pair<int,int>>{{o.n, 1}} : groups(o);
    for (auto [len, cnt] : gs) {
        ggml_init_params ip = { ggml_tensor_overhead()*64 + ggml_graph_overhead(), nullptr, true }; ggml_context * c = ggml_init(ip);
        ggml_tensor * q = ggml_new_tensor_4d(c, GGML_TYPE_F32, o.d, o.h, len, cnt), * k = ggml_new_tensor_4d(c, GGML_TYPE_F16, o.d, len, o.h, cnt), * v = ggml_dup_tensor(c, k);
        ggml_tensor * m = dense || with_mask ? ggml_new_tensor_2d(c, GGML_TYPE_F16, len, len) : nullptr;
        ggml_tensor * r = ggml_flash_attn_ext(c, ggml_permute(c, q, 0, 2, 1, 3), k, v, m, o.scale, 0.0f, 0.0f); ggml_prec_set_acc(r, GGML_PREC_F32);
        ggml_cgraph * gf = ggml_new_graph(c); ggml_build_forward_expand(gf, r); ggml_backend_buffer_t b = ggml_backend_alloc_ctx_tensors(c, be);
        std::vector<ggml_fp16_t> kk(ggml_nelements(k)), vv(kk.size());
        for (int w = 0; w < cnt; w++) for (int h = 0; h < o.h; h++) { size_t dst = ((size_t) w*o.h + h)*len*o.d, src = ((size_t) h*o.n + s + (size_t) w*len)*o.d; memcpy(&kk[dst], &o.k[src], 2ull*len*o.d); memcpy(&vv[dst], &o.v[src], 2ull*len*o.d); }
        ggml_backend_tensor_set(q, &o.q[(size_t) s*o.h*o.d], 0, ggml_nbytes(q)); ggml_backend_tensor_set(k, kk.data(), 0, ggml_nbytes(k)); ggml_backend_tensor_set(v, vv.data(), 0, ggml_nbytes(v));
        if (m) { std::vector<ggml_fp16_t> z((size_t) len*len, ggml_fp32_to_fp16(0.0f)); ggml_backend_tensor_set(m, dense ? o.m.data() : z.data(), 0, ggml_nbytes(m)); }
        if (ggml_backend_graph_compute(be, gf) != GGML_STATUS_SUCCESS) { printf("compute failed\n"); exit(1); }
        ggml_backend_tensor_get(r, &out[(size_t) s*o.h*o.d], 0, ggml_nbytes(r)); ggml_backend_buffer_free(b); ggml_free(c); s += len*cnt;
    }
    return out;
}
static double err(const vf & a, const vf & r) { double x = 0, y = 0; for (size_t i = 0; i < a.size(); i++) { double d = (double) a[i] - r[i]; x += d*d; y += (double) r[i]*r[i]; } return std::sqrt(x/y); }
struct Ctl { std::string arm; ggml_backend_t gpu, cpu; int il = 0; bool ops = false; std::mt19937 rng{1}; };
static vb raw(ggml_tensor * t) { vb d(ggml_nbytes(t)); ggml_backend_tensor_get(t, d.data(), 0, d.size()); return d; }
static bool cb(ggml_tensor * t, bool ask, void * ud) {
    Ctl & C = *(Ctl *) ud; const bool all = C.arm == "exact_all"; const bool hit = t->op == GGML_OP_FLASH_ATTN_EXT && (t->src[3] || all) && C.arm != "none";
    if (ask) return hit; if (!hit) return true;
    ggml_tensor * q = t->src[0], * k = t->src[1], * v = t->src[2], * m = t->src[3]; Op o; o.d = q->ne[0]; o.n = q->ne[1]; o.h = q->ne[2]; memcpy(&o.scale, t->op_params, 4);
    if (k->type != GGML_TYPE_F16 || v->type != GGML_TYPE_F16 || !ggml_is_contiguous(k) || !ggml_is_contiguous(v) || q->ne[3] != 1 || (m && (m->type != GGML_TYPE_F16 || m->ne[0] != o.n || m->ne[1] != o.n))) { printf("unexpected shape\n"); exit(1); }
    vb Q = raw(q), K = raw(k), V = raw(v), M; o.q.resize((size_t) o.d*o.h*o.n);
    for (int j = 0; j < o.n; j++) for (int h = 0; h < o.h; h++) memcpy(&o.q[((size_t) j*o.h + h)*o.d], &Q[j*q->nb[1] + h*q->nb[2]], 4ull*o.d);
    o.k.resize(K.size()/2); memcpy(o.k.data(), K.data(), K.size()); o.v.resize(V.size()/2); memcpy(o.v.data(), V.data(), V.size()); if (m) { M = raw(m); o.m.resize(M.size()/2); memcpy(o.m.data(), M.data(), M.size()); }
    vf cur(ggml_nelements(t)); ggml_backend_tensor_get(t, cur.data(), 0, ggml_nbytes(t)); vf put;
    if (C.ops) { vf e = exact(o), w = ggml_fa(C.gpu, o, false, false), wm = ggml_fa(C.gpu, o, false, true), d = ggml_fa(C.gpu, o, true, false), c = ggml_fa(C.cpu, o, false, false);
        float qm = 0; for (float x : o.q) qm = std::max(qm, std::fabs(x));
        printf("OP %d n=%d err_vs_f64: encoder=%.3e dense=%.3e win=%.3e win_zero_mask=%.3e cpu_win=%.3e | dense==encoder %d | win-vs-dense %.3e qmax %.1f\n", C.il, o.n, err(cur, e), err(d, e), err(w, e), err(wm, e), err(c, e), d == cur, err(w, d), qm); fflush(stdout); }
    if (C.arm == "win") put = ggml_fa(C.gpu, o, false, false); else if (C.arm == "win_mask") put = ggml_fa(C.gpu, o, false, true); else if (C.arm == "cpu_op") put = ggml_fa(C.cpu, o, false, false);
    else if (C.arm == "exact" || all) put = exact(o);
    else if (C.arm.rfind("noise", 0) == 0) { put = cur; const float a = std::atof(C.arm.c_str() + 5); std::normal_distribution<float> nd; for (float & x : put) x *= 1.0f + a*nd(C.rng); }
    if (!put.empty()) ggml_backend_tensor_set(t, put.data(), 0, ggml_nbytes(t));
    C.il++; return true;
}
int main(int argc, char ** argv) {
    if (argc < 9) return 2;
    const int w = atoi(argv[4]), h = atoi(argv[5]); ggml_backend_load_all_from_path(getenv("FA_LIBS")); llama_backend_init(); ggml_backend_dev_t dev = nullptr;
    for (size_t i = 0; i < ggml_backend_dev_count(); i++) { auto * d = ggml_backend_dev_get(i); printf("device %s\n", ggml_backend_dev_name(d)); if (!strcmp(ggml_backend_dev_name(d), argv[7])) dev = d; }
    if (!dev) { printf("no device %s\n", argv[7]); return 3; }
    const bool gpu = ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU; auto mp = llama_model_default_params(); mp.vocab_only = true; mp.n_gpu_layers = 0; llama_model * mdl = llama_model_load_from_file(argv[1], mp); if (!mdl) return 4;
    vb px((size_t) w*h*3); FILE * f = fopen(argv[3], "rb"); if (!f || fread(px.data(), 1, px.size(), f) != px.size()) return 5; fclose(f);
    Ctl C; C.gpu = ggml_backend_dev_init(dev, nullptr); C.cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    if (auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(C.cpu))) { auto fn = (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads"); if (fn) fn(C.cpu, atoi(getenv("FA_THREADS") ? getenv("FA_THREADS") : "4")); }
    for (char * a = strtok(argv[8], ","); a; a = strtok(nullptr, ",")) {
        std::string name = a; C.ops = name == "ops"; C.arm = C.ops ? "keep" : name == "nofa" || name == "plain" ? "none" : name; C.il = 0;
        auto p = mtmd_context_params_default(); p.use_gpu = gpu; p.device = gpu ? dev : nullptr; p.warmup = false; p.n_threads = atoi(getenv("FA_THREADS") ? getenv("FA_THREADS") : "4"); p.image_max_tokens = 4096;
        p.flash_attn_type = name == "nofa" ? LLAMA_FLASH_ATTN_TYPE_DISABLED : LLAMA_FLASH_ATTN_TYPE_ENABLED; if (name != "plain") { p.cb_eval = cb; p.cb_eval_user_data = &C; }
        mtmd_context * ctx = mtmd_init_from_file(argv[2], mdl, p); if (!ctx) return 6; mtmd_bitmap * bm = mtmd_bitmap_init(w, h, px.data()); mtmd_input_text tx = { mtmd_default_marker(), strlen(mtmd_default_marker()), false, true }; auto * ch = mtmd_input_chunks_init(); const mtmd_bitmap * bs[1] = { bm };
        if (mtmd_tokenize(ctx, ch, &tx, bs, 1)) return 7;
        for (size_t i = 0; i < mtmd_input_chunks_size(ch); i++) { auto * c = mtmd_input_chunks_get(ch, i); if (mtmd_input_chunk_get_type(c) != MTMD_INPUT_CHUNK_TYPE_IMAGE) continue; const int64_t t0 = ggml_time_ms(); if (mtmd_encode_chunk(ctx, c)) return 8;
            const size_t n = mtmd_input_chunk_get_n_tokens(c) * (size_t) atoi(getenv("FA_EMBD")); FILE * o = fopen((std::string(argv[6]) + "_" + name + ".bin").c_str(), "wb"); fwrite(mtmd_get_output_embd(ctx), 4, n, o); fclose(o); printf("ARM %s tokens %zu masked_nodes %d ms %lld\n", name.c_str(), mtmd_input_chunk_get_n_tokens(c), C.il, (long long) (ggml_time_ms() - t0)); fflush(stdout); }
        mtmd_input_chunks_free(ch); mtmd_bitmap_free(bm); mtmd_free(ctx);
    }
    printf("PROBE_DONE\n"); return 0;
}
