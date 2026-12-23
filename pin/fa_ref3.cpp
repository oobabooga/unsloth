// fa_ref: FLASH_ATTN_EXT on real tensors against an fp64 reference.
//   dump MODEL TEXT KVTYPE OUT N_TOKENS HEAD TARGET[,TARGET]   capture the op's inputs and output from a prompt (n_kv == TARGET)
//   run  DEVICE IN OUT                                          the op alone on the same inputs
//   cmp  IN NAME=OUT [NAME=OUT...]                              errors of each output against fp64, plus emulated fp16 steps
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>
#include <set>
#include <string>
#include <thread>
#include <vector>
struct tns { int32_t type = 0; int64_t ne[4] = {0, 0, 0, 0}; std::vector<uint8_t> d; };
struct rec { char name[64] = {0}; char op[GGML_MAX_OP_PARAMS] = {0}; tns t[6]; }; // q k v mask out sinks
static void die(const std::string & s) { fprintf(stderr, "fa_ref: %s\n", s.c_str()); exit(2); }
static void put(FILE * f, const rec & r) {
    fwrite(r.name, 1, 64, f); fwrite(r.op, 1, sizeof(r.op), f);
    for (const tns & t : r.t) { const uint64_t n = t.d.size(); fwrite(&t.type, 4, 1, f); fwrite(t.ne, 8, 4, f); fwrite(&n, 8, 1, f); if (n && fwrite(t.d.data(), 1, n, f) != n) die("write"); }
}
static bool get(FILE * f, rec & r) {
    if (fread(r.name, 1, 64, f) != 64) return false;
    if (fread(r.op, 1, sizeof(r.op), f) != sizeof(r.op)) die("read");
    for (tns & t : r.t) { uint64_t n = 0; if (fread(&t.type, 4, 1, f) != 1 || fread(t.ne, 8, 4, f) != 4 || fread(&n, 8, 1, f) != 1) die("read"); t.d.resize(n); if (n && fread(t.d.data(), 1, n, f) != n) die("read"); }
    if (const char * e = getenv("FA_NQ")) { // only the last n queries of the captured op: the shape of a decode step
        const int64_t n = std::min<int64_t>(atoll(e), r.t[0].ne[1]), nq = r.t[0].ne[1]; tns & q = r.t[0], & m = r.t[3], & o = r.t[4]; std::vector<uint8_t> x; const size_t qr = ggml_row_size((ggml_type) q.type, q.ne[0]), mr = ggml_row_size((ggml_type) m.type, m.ne[0]), oq = o.d.size() / nq;
        for (int64_t h = 0; h < q.ne[2]; h++) x.insert(x.end(), q.d.begin() + (h * nq + nq - n) * qr, q.d.begin() + (h + 1) * nq * qr); q.d = x; q.ne[1] = n;
        m.d = std::vector<uint8_t>(m.d.begin() + (nq - n) * mr, m.d.begin() + nq * mr); m.ne[1] = n; o.d = std::vector<uint8_t>(o.d.begin() + (nq - n) * oq, o.d.end()); if (o.ne[2] != nq) die("output shape"); o.ne[2] = n;
    }
    return true;
}
static tns grab(const ggml_tensor * t) { // rows packed in ne order
    tns o; o.type = t->type; memcpy(o.ne, t->ne, sizeof(o.ne)); std::vector<uint8_t> raw(ggml_nbytes(t)); ggml_backend_tensor_get(t, raw.data(), 0, raw.size());
    const size_t rs = ggml_row_size(t->type, t->ne[0]); o.d.resize(rs * t->ne[1] * t->ne[2] * t->ne[3]); size_t w = 0;
    for (int64_t c = 0; c < t->ne[3]; c++) for (int64_t b = 0; b < t->ne[2]; b++) for (int64_t a = 0; a < t->ne[1]; a++, w += rs) memcpy(&o.d[w], &raw[a * t->nb[1] + b * t->nb[2] + c * t->nb[3]], rs);
    return o;
}
struct cbs { FILE * f; int64_t head; std::set<int64_t> targets; std::set<std::string> seen; int n = 0; };
static bool cb(ggml_tensor * t, bool ask, void * u) {
    cbs & c = *(cbs *) u;
    if (t->op != GGML_OP_FLASH_ATTN_EXT || t->src[0]->ne[0] != c.head || !c.targets.count(t->src[1]->ne[1]) || t->src[0]->ne[1] <= 8) return !ask;
    const std::string key = std::string(t->name) + "/" + std::to_string(t->src[1]->ne[1]);
    if (c.seen.count(key)) return !ask;
    if (ask) return true;
    c.seen.insert(key); rec r; snprintf(r.name, 64, "%s", key.c_str()); memcpy(r.op, t->op_params, sizeof(r.op));
    for (int i = 0; i < 4; i++) { if (!t->src[i]) die("no mask"); r.t[i] = grab(t->src[i]); }
    if (t->src[4]) { r.t[5] = grab(t->src[4]); if (r.t[5].type != GGML_TYPE_F32) die("sink type"); }
    for (int i = 5; i < GGML_MAX_SRC; i++) if (t->src[i]) die("unexpected source " + std::to_string(i));
    r.t[4] = grab(t); put(c.f, r); c.n++; return true;
}
static int dump(char ** a) {
    ggml_backend_load_all(); llama_backend_init(); llama_model_params mp = llama_model_default_params(); mp.n_gpu_layers = getenv("FA_NGL") ? atoi(getenv("FA_NGL")) : 99;
    llama_model * m = llama_model_load_from_file(a[0], mp); if (!m) die("model");
    FILE * tf = fopen(a[1], "rb"); if (!tf) die("text"); std::string s; char buf[65536]; size_t k; while ((k = fread(buf, 1, sizeof(buf), tf)) > 0) s.append(buf, k); fclose(tf);
    const int N = atoi(a[4]); std::vector<llama_token> tk(s.size() + 16); const int nt = llama_tokenize(llama_model_get_vocab(m), s.data(), (int) s.size(), tk.data(), (int) tk.size(), true, true); if (nt < N) die("text too short: " + std::to_string(nt));
    cbs c; c.f = fopen(a[3], "wb"); c.head = atoll(a[5]); for (char * p = strtok(a[6], ","); p; p = strtok(nullptr, ",")) c.targets.insert(atoll(p));
    llama_context_params cp = llama_context_default_params(); cp.n_ctx = N; cp.n_batch = 2048; cp.n_ubatch = 512; cp.n_seq_max = 1; cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED; cp.cb_eval = cb; cp.cb_eval_user_data = &c;
    cp.type_k = cp.type_v = std::string(a[2]) == "q8_0" ? GGML_TYPE_Q8_0 : GGML_TYPE_F16; cp.n_threads = cp.n_threads_batch = 8;
    llama_context * x = llama_init_from_model(m, cp); if (!x) die("context");
    for (int i = 0; i < N; i += 2048) if (llama_decode(x, llama_batch_get_one(&tk[i], std::min(2048, N - i)))) die("decode");
    fclose(c.f); printf("dumped %d ops\n", c.n); llama_free(x); llama_model_free(m); return c.n ? 0 : 3;
}
// FA_ROWS=ordered|broken|random: K/V sit in a larger cache in the layout of the KV cache, the op reads them through a row list (as with a cache shared by 4 slots)
static ggml_tensor * build0(ggml_context * c, rec & r, ggml_tensor ** t, std::vector<int32_t> & list, std::vector<uint8_t> * kv) {
    const char * m = getenv("FA_ROWS"); if (!m || !*m) { for (int i = 0; i < 4; i++) t[i] = ggml_new_tensor(c, (ggml_type) r.t[i].type, 4, r.t[i].ne); t[4] = nullptr; return ggml_flash_attn_ext(c, t[0], t[1], t[2], t[3], 1.0f, 0.0f, 0.0f); }
    const int64_t n = r.t[1].ne[1], M = !strcmp(m, "ordered") ? n : n + (n / 4 + 255) / 256 * 256; list.resize(n);
    if (!strcmp(m, "ordered")) for (int64_t i = 0; i < n; i++) list[i] = (int32_t) i;
    else if (!strcmp(m, "broken")) { int64_t at = 0, left = M - n, i = 0, run = 0; uint32_t x = 1; while (i < n) { x = x * 1103515245u + 12345u; run = 1 + (x >> 16) % 700; for (int64_t j = 0; j < run && i < n; j++) list[i++] = (int32_t) at++; x = x * 1103515245u + 12345u; const int64_t g = std::min<int64_t>(left, (x >> 16) % 200); at += g; left -= g; } }
    else { std::vector<int32_t> p(M); for (int64_t i = 0; i < M; i++) p[i] = (int32_t) i; uint32_t x = 7; for (int64_t i = M - 1; i > 0; i--) { x ^= x << 13; x ^= x >> 17; x ^= x << 5; std::swap(p[i], p[x % (i + 1)]); } std::copy(p.begin(), p.begin() + n, list.begin()); }
    t[0] = ggml_new_tensor(c, (ggml_type) r.t[0].type, 4, r.t[0].ne); t[3] = ggml_new_tensor(c, (ggml_type) r.t[3].type, 4, r.t[3].ne); t[4] = ggml_new_tensor_1d(c, GGML_TYPE_I32, n);
    ggml_tensor * pv[2];
    for (int i = 1; i <= 2; i++) {
        const tns & s = r.t[i]; const int64_t H = s.ne[2]; if (s.ne[3] != 1) die("streams"); t[i] = ggml_new_tensor_3d(c, (ggml_type) s.type, s.ne[0], H, M); pv[i - 1] = ggml_permute(c, t[i], 0, 2, 1, 3);
        const size_t rs = ggml_row_size((ggml_type) s.type, s.ne[0]); kv[i].resize(rs * H * M);
        for (int64_t k = 0; k < M; k++) for (int64_t h = 0; h < H; h++) memcpy(&kv[i][(k * H + h) * rs], &s.d[(h * n + (k * 7919 + 13) % n) * rs], rs); // cells of other chats: wrong rows
        for (int64_t k = 0; k < n; k++) for (int64_t h = 0; h < H; h++) memcpy(&kv[i][(list[k] * H + h) * rs], &s.d[(h * n + k) * rs], rs);
    }
    return ggml_flash_attn_ext_rows(c, t[0], pv[0], pv[1], t[3], t[4], 1.0f, 0.0f, 0.0f);
}
static ggml_tensor * g_sinks = nullptr; // learned sinks (gpt-oss), one value per query head
static ggml_tensor * build(ggml_context * c, rec & r, ggml_tensor ** t, std::vector<int32_t> & list, std::vector<uint8_t> * kv) {
    ggml_tensor * y = build0(c, r, t, list, kv); g_sinks = nullptr;
    if (!r.t[5].d.empty()) { g_sinks = ggml_new_tensor_1d(c, GGML_TYPE_F32, r.t[5].ne[0]); ggml_flash_attn_ext_set_sinks(y, g_sinks); }
    return y;
}
static void fill(const rec & r, ggml_tensor ** t, const std::vector<int32_t> & list, const std::vector<uint8_t> * kv) {
    if (g_sinks) ggml_backend_tensor_set(g_sinks, r.t[5].d.data(), 0, r.t[5].d.size());
    for (int i = 0; i < 4; i++) { const std::vector<uint8_t> & d = t[4] && (i == 1 || i == 2) ? kv[i] : r.t[i].d; if (d.size() != ggml_nbytes(t[i])) die("size"); ggml_backend_tensor_set(t[i], d.data(), 0, d.size()); }
    if (t[4]) ggml_backend_tensor_set(t[4], list.data(), 0, list.size() * 4);
}
static int run(char ** a) {
    ggml_backend_load_all(); ggml_backend_dev_t dev = ggml_backend_dev_by_name(a[0]); if (!dev) die("device"); ggml_backend_t be = ggml_backend_dev_init(dev, nullptr); FILE * f = fopen(a[1], "rb"), * o = fopen(a[2], "wb"); if (!f || !o) die("file"); rec r;
    while (get(f, r)) {
        ggml_init_params ip = {ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true}; ggml_context * c = ggml_init(ip); ggml_tensor * t[5]; std::vector<int32_t> list; std::vector<uint8_t> kv[3];
        ggml_tensor * y = build(c, r, t, list, kv); memcpy(y->op_params, r.op, sizeof(r.op)); ggml_cgraph * g = ggml_new_graph(c); ggml_build_forward_expand(g, y);
        if (!ggml_backend_dev_supports_op(dev, y)) die("not supported"); ggml_backend_buffer_t b = ggml_backend_alloc_ctx_tensors(c, be); if (!b) die("alloc");
        fill(r, t, list, kv);
        if (ggml_backend_graph_compute(be, g) != GGML_STATUS_SUCCESS) die("compute");
        tns w = grab(y); const uint64_t n = w.d.size(); fwrite(&n, 8, 1, o); fwrite(w.d.data(), 1, n, o); ggml_backend_buffer_free(b); ggml_free(c);
    }
    fclose(o); ggml_backend_free(be); return 0;
}
static std::vector<float> f32(const tns & t) {
    const int64_t n = t.ne[0] * t.ne[1] * t.ne[2] * t.ne[3]; std::vector<float> o(n);
    if (t.type == GGML_TYPE_F32) memcpy(o.data(), t.d.data(), n * 4); else if (t.type == GGML_TYPE_F16) ggml_fp16_to_fp32_row((const ggml_fp16_t *) t.d.data(), o.data(), n); else ggml_get_type_traits((ggml_type) t.type)->to_float(t.d.data(), o.data(), n);
    return o;
}
static inline float h16(float x) { return _cvtsh_ss(_cvtss_sh(x, 0)); }
static void h16v(float * x, int n) { for (int i = 0; i + 8 <= n; i += 8) _mm256_storeu_ps(x + i, _mm256_cvtph_ps(_mm256_cvtps_ph(_mm256_loadu_ps(x + i), 0))); }
// error statistics of out against ref; e = out - ref
static void stats(const char * rn, const char * an, const std::vector<double> & ref, const std::vector<float> & out, const std::vector<float> * emu, int64_t D, int64_t H, int64_t nq) {
    double rr = 0, rr1 = 0, or_ = 0, ee = 0, se = 0, sg = 0, mx = 0, xe = 0, xx = 0, bm = 0; const size_t n = ref.size(); if (out.size() != n) die("size");
    std::vector<double> m(D * H, 0.0);
    for (size_t i = 0; i < n; i++) { const double r = ref[i], e = out[i] - r; rr += r * r; rr1 += fabs(r); or_ += out[i] * r; ee += e * e; se += e; sg += r < 0 ? -e : e; mx = std::max(mx, fabs(e)); m[i % (D * H)] += e; if (emu) { const double x = (*emu)[i] - r; xe += x * e; xx += x * x; } }
    for (double x : m) bm += x * x;
    const double rms = sqrt(rr / n), noise = ee * nq / (double) nq; // |sum over q of e|^2 is about sum of e^2 for independent errors
    printf("RESULT %s | %s | gain %+.3e | signed %+.3e | toward zero %+.3e | rms %.3e | max %.3e | mean-over-tokens ratio %.2f | cos with emulation %.3f\n", rn, an, or_ / rr - 1, se / n / rms, -sg / rr1, sqrt(ee / n) / rms, mx / rms, ee > 0 ? sqrt(bm / noise) : 0.0, emu && xx > 0 && ee > 0 ? xe / sqrt(xx * ee) : 0.0);
}
// keep every st-th query of a [row, H, nq] or [row, nq, H] array
static void thin(std::vector<uint8_t> & d, size_t row, int64_t inner, int64_t nq, int64_t outer, int64_t st) {
    std::vector<uint8_t> x; for (int64_t o = 0; o < outer; o++) for (int64_t q = 0; q < nq; q += st) x.insert(x.end(), d.begin() + (o * nq + q) * inner * row, d.begin() + (o * nq + q + 1) * inner * row); d = x;
}
static inline void axpy(float * y, const float * v, float p, int64_t n) { for (int64_t i = 0; i < n; i++) y[i] += p * v[i]; }
static void axpy16(float * y, const float * v, float p, int64_t n) { const __m256 w = _mm256_set1_ps(p); for (int64_t i = 0; i + 8 <= n; i += 8) _mm256_storeu_ps(y + i, _mm256_cvtph_ps(_mm256_cvtps_ph(_mm256_fmadd_ps(w, _mm256_loadu_ps(v + i), _mm256_loadu_ps(y + i)), 0))); }
// one fp16 step at a time, everything else fp32: E[0..], then all of them together, rounding after every product (tile kernel) or every 16 (matrix instruction)
enum { E_Q, E_W, E_W8, E_RS, E_FIN, E_S1, E_S16, E_ALL1, E_ALL16, NE };
static const char * EN[NE] = {"step: Q in fp16", "step: weights in fp16", "step: weights in fp16, exact 1/8", "step: running max rescale in fp16", "step: result stored in fp16 before the division", "step: sum in fp16, rounded every product", "step: sum in fp16, rounded every 16", "all steps, sum rounded every product", "all steps, sum rounded every 16"};
static int cmp(int na, char ** a) {
    FILE * f = fopen(a[0], "rb"); if (!f) die("in"); std::vector<std::pair<std::string, FILE *>> arms; rec r; const int64_t st = getenv("FA_STRIDE") ? atoll(getenv("FA_STRIDE")) : 1; const bool emu = !getenv("FA_NOEMU");
    for (int i = 1; i < na; i++) { std::string s = a[i]; const size_t p = s.find('='); FILE * o = fopen(s.substr(p + 1).c_str(), "rb"); if (!o) die(s); arms.push_back({s.substr(0, p), o}); }
    while (get(f, r)) {
        const int64_t D = r.t[1].ne[0], DV = r.t[2].ne[0], nk = r.t[1].ne[1], Hk = r.t[1].ne[2], nq0 = r.t[0].ne[1], H = r.t[0].ne[2], gq = H / Hk, nm = r.t[3].ne[0], nq = (nq0 + st - 1) / st; float scale, cap; memcpy(&scale, r.op, 4); memcpy(&cap, r.op + 8, 4);
        std::vector<std::vector<float>> outs; std::vector<std::string> nam; auto add = [&](const std::string & n, std::vector<uint8_t> d) { if ((int64_t) d.size() != DV * H * nq0 * 4) die("size of " + n); thin(d, 4, DV * H, nq0, 1, st); std::vector<float> o(d.size() / 4); memcpy(o.data(), d.data(), d.size()); outs.push_back(o); nam.push_back(n); };
        add("in the model graph", r.t[4].d); for (auto & p : arms) { uint64_t n = 0; if (fread(&n, 8, 1, p.second) != 1) die("arm " + p.first); std::vector<uint8_t> d(n); if (fread(d.data(), 1, n, p.second) != n) die("arm"); add(p.first, d); }
        thin(r.t[0].d, ggml_row_size((ggml_type) r.t[0].type, D), 1, nq0, H, st); r.t[0].ne[1] = nq; r.t[3].d.resize(ggml_row_size((ggml_type) r.t[3].type, nm) * nq0); thin(r.t[3].d, ggml_row_size((ggml_type) r.t[3].type, nm), 1, nq0, 1, st); r.t[3].ne[1] = nq;
        const float * SK = r.t[5].d.empty() ? nullptr : (const float *) r.t[5].d.data(); if (SK && r.t[5].ne[0] != H) die("sinks"); if (SK && emu) die("no step emulation with sinks");
        const std::vector<float> Q = f32(r.t[0]), K = f32(r.t[1]), V = f32(r.t[2]), M = f32(r.t[3]); std::vector<double> ref(DV * H * nq); std::vector<std::vector<float>> E(NE, std::vector<float>(emu ? ref.size() : 0));
        const int nt = std::max(1u, std::min(32u, std::thread::hardware_concurrency())); std::vector<std::thread> th;
        for (int it = 0; it < nt; it++) th.emplace_back([&, it] {
            std::vector<double> kq(nk), y(DV); std::vector<float> kh(nk), qh(D); std::vector<char> on(nk); std::vector<std::vector<float>> A(NE, std::vector<float>(DV)); std::vector<float> s0(DV), s1(DV);
            for (int64_t w = it; w < H * nq; w += nt) {
                const int64_t h = w % H, q = w / H, hk = h / gq; const float * qv = &Q[(h * nq + q) * D], * mv = &M[q * nm], * k0 = &K[hk * nk * D], * v0 = &V[hk * nk * DV]; double mx = -1e300, mh = -1e300;
                for (int64_t i = 0; i < D; i++) qh[i] = h16(h16(qv[i]) * h16(scale));
                for (int64_t j = 0; j < nk; j++) {
                    on[j] = mv[j] > -1e8f; if (!on[j]) continue; double z = 0; float zh = 0; const float * kv = k0 + j * D; for (int64_t i = 0; i < D; i++) z += (double) kv[i] * qv[i]; if (emu) for (int64_t i = 0; i < D; i++) zh += kv[i] * qh[i];
                    z *= scale; if (cap != 0.0f) { z = cap * tanh(z / cap); zh = cap * tanhf(zh / cap); } kq[j] = z + mv[j]; kh[j] = zh + mv[j]; mx = std::max(mx, kq[j]); mh = std::max(mh, (double) kh[j]);
                }
                double sum = 0; if (SK) { mx = std::max(mx, (double) SK[h]); sum = exp((double) SK[h] - mx); } std::fill(y.begin(), y.end(), 0.0); for (int64_t j = 0; j < nk; j++) if (on[j]) { const double P = exp(kq[j] - mx); sum += P; const float * v = v0 + j * DV; for (int64_t i = 0; i < DV; i++) y[i] += P * v[i]; }
                const size_t o = (size_t) w * DV; for (int64_t i = 0; i < DV; i++) ref[o + i] = y[i] / sum;
                if (!emu) continue;
                for (auto & x : A) std::fill(x.begin(), x.end(), 0.0f); double rm = -1e30, sq = 0; const double off = 3.0 * 0.6931, l8 = log(8.0); float sr = 0; // rm: running maximum as the kernels keep it (top weight about 1/8)
                for (int64_t j0 = 0; j0 < nk; j0 += 32) {
                    double nm_ = rm; for (int64_t j = j0; j < std::min(nk, j0 + 32); j++) if (on[j]) nm_ = std::max(nm_, kq[j] + off); if (nm_ < -1e29) continue; const float sc = rm < -1e29 ? 0.0f : (float) exp(rm - nm_), sch = h16(sc); rm = nm_; sr *= sc;
                    if (sc != 1.0f) { for (int e : {E_W, E_S1, E_S16}) for (float & x : A[e]) x *= sc; for (float & x : A[E_RS]) x = h16(x * sch); for (int e : {E_ALL1, E_ALL16}) for (float & x : A[e]) x = h16(x * sch); h16v(A[E_S1].data(), DV); h16v(A[E_S16].data(), DV); }
                    for (int64_t j1 = j0; j1 < std::min(nk, j0 + 32); j1 += 16) {
                        std::fill(s0.begin(), s0.end(), 0.0f); std::fill(s1.begin(), s1.end(), 0.0f);
                        for (int64_t j = j1; j < std::min(nk, j1 + 16); j++) if (on[j]) {
                            const float * v = v0 + j * DV; const float p = (float) exp(kq[j] - rm), ph = h16(p), p8 = h16((float) exp(kq[j] - mx - l8)), pq = (float) exp(kh[j] - mh); sr += p; sq += pq;
                            axpy(A[E_Q].data(), v, pq, DV); axpy(A[E_W].data(), v, ph, DV); axpy(A[E_W8].data(), v, p8, DV); axpy(A[E_RS].data(), v, p, DV); axpy16(A[E_S1].data(), v, p, DV); axpy16(A[E_ALL1].data(), v, ph, DV); axpy(s0.data(), v, p, DV); axpy(s1.data(), v, ph, DV);
                        }
                        for (int64_t i = 0; i < DV; i++) { A[E_S16][i] += s0[i]; A[E_ALL16][i] += s1[i]; } h16v(A[E_S16].data(), DV); h16v(A[E_ALL16].data(), DV);
                    }
                }
                const double top = exp(mx - rm); for (int64_t i = 0; i < DV; i++) { E[E_Q][o + i] = A[E_Q][i] / sq; E[E_W][o + i] = A[E_W][i] / sr; E[E_W8][o + i] = A[E_W8][i] / (sum / 8.0); E[E_RS][o + i] = A[E_RS][i] / sr; E[E_FIN][o + i] = h16((float) (y[i] * top)) / sr; for (int e : {E_S1, E_S16, E_ALL1, E_ALL16}) E[e][o + i] = A[e][i] / sr; }
            }
        });
        for (auto & t : th) t.join();
        printf("OP %s D=%lld heads=%lld/%lld nq=%lld nkv=%lld K=%s scale=%g softcap=%g\n", r.name, (long long) D, (long long) H, (long long) Hk, (long long) nq0, (long long) nk, ggml_type_name((ggml_type) r.t[1].type), scale, cap);
        if (emu) for (int e = 0; e < NE; e++) stats(r.name, EN[e], ref, E[e], nullptr, DV, H, nq);
        for (size_t i = 0; i < outs.size(); i++) { stats(r.name, nam[i].c_str(), ref, outs[i], emu ? &E[E_ALL1] : nullptr, DV, H, nq); if (emu) stats(r.name, (nam[i] + " (cos with every 16)").c_str(), ref, outs[i], &E[E_ALL16], DV, H, nq); }
        fflush(stdout);
    }
    return 0;
}
// time DEVICE IN REPS: median time of one call of each captured op (first op of each n_kv), the graph alone
static int timeop(char ** a) {
    ggml_backend_load_all(); ggml_backend_dev_t dev = ggml_backend_dev_by_name(a[0]); if (!dev) die("device"); ggml_backend_t be = ggml_backend_dev_init(dev, nullptr); FILE * f = fopen(a[1], "rb"); if (!f) die("file"); rec r; std::set<int64_t> seen;
    while (get(f, r)) {
        if (!seen.insert(r.t[1].ne[1]).second) continue;
        ggml_init_params ip = {ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true}; ggml_context * c = ggml_init(ip); ggml_tensor * t[5]; std::vector<int32_t> list; std::vector<uint8_t> kv[3];
        ggml_tensor * y = build(c, r, t, list, kv); memcpy(y->op_params, r.op, sizeof(r.op)); ggml_cgraph * g = ggml_new_graph(c); ggml_build_forward_expand(g, y);
        ggml_backend_buffer_t b = ggml_backend_alloc_ctx_tensors(c, be); if (!b) die("alloc"); fill(r, t, list, kv);
        const int n = atoi(a[2]); std::vector<double> v; for (int i = 0; i < n + 5; i++) { ggml_backend_synchronize(be); const int64_t t0 = ggml_time_us(); if (ggml_backend_graph_compute(be, g) != GGML_STATUS_SUCCESS) die("compute"); ggml_backend_synchronize(be); if (i >= 5) v.push_back(ggml_time_us() - t0); }
        std::sort(v.begin(), v.end()); printf("TIME n_kv %lld nq %lld K %s median %.1f us p10 %.1f\n", (long long) r.t[1].ne[1], (long long) r.t[0].ne[1], ggml_type_name((ggml_type) r.t[1].type), v[n / 2], v[n / 10]); ggml_backend_buffer_free(b); ggml_free(c);
    }
    ggml_backend_free(be); return 0;
}
// pp MODEL TEXT KVTYPE N ROUNDS: prompt speed at N tokens and over its first quarter
static int pp(char ** a) {
    ggml_backend_load_all(); llama_backend_init(); llama_model_params mp = llama_model_default_params(); mp.n_gpu_layers = getenv("FA_NGL") ? atoi(getenv("FA_NGL")) : 99; llama_model * m = llama_model_load_from_file(a[0], mp); if (!m) die("model");
    FILE * tf = fopen(a[1], "rb"); if (!tf) die("text"); std::string s; char buf[65536]; size_t k; while ((k = fread(buf, 1, sizeof(buf), tf)) > 0) s.append(buf, k); fclose(tf);
    const int N = atoi(a[3]); std::vector<llama_token> tk(s.size() + 16); if (llama_tokenize(llama_model_get_vocab(m), s.data(), (int) s.size(), tk.data(), (int) tk.size(), true, true) < N) die("text too short");
    llama_context_params cp = llama_context_default_params(); cp.n_ctx = N; cp.n_batch = 2048; cp.n_ubatch = 512; const int sl = getenv("FA_SLOTS") ? atoi(getenv("FA_SLOTS")) : 0; cp.n_seq_max = sl ? 4 : 1; cp.kv_unified = sl > 0; cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED; cp.type_k = cp.type_v = std::string(a[2]) == "q8_0" ? GGML_TYPE_Q8_0 : GGML_TYPE_F16; cp.n_threads = cp.n_threads_batch = 8;
    llama_context * x = llama_init_from_model(m, cp); if (!x) die("context");
    for (int r = -1; r < atoi(a[4]); r++) { llama_memory_clear(llama_get_memory(x), true); llama_synchronize(x); const int64_t t0 = ggml_time_us(); double q = 0; for (int i = 0; i < N; i += 2048) { const int nb = std::min(2048, N - i); if (sl < 2) { if (llama_decode(x, llama_batch_get_one(&tk[i], nb))) die("decode"); } else { llama_batch b = llama_batch_init(nb, 0, 1); b.n_tokens = nb; const int s0 = (i / 2048) % sl, p0 = i / 2048 / sl * 2048; for (int j = 0; j < nb; j++) { b.token[j] = tk[i + j]; b.pos[j] = p0 + j; b.n_seq_id[j] = 1; b.seq_id[j][0] = s0; b.logits[j] = j == nb - 1; } if (llama_decode(x, b)) die("decode"); llama_batch_free(b); } if (i + 2048 == N / 4) { llama_synchronize(x); q = (ggml_time_us() - t0) / 1e6; } } llama_synchronize(x); if (r >= 0) printf("PP n %d %s: %.1f tok/s, first quarter %.1f tok/s\n", N, a[2], N / ((ggml_time_us() - t0) / 1e6), q > 0 ? N / 4 / q : 0.0); }
    llama_free(x); llama_model_free(m); return 0;
}
int main(int n, char ** v) {
    if (n >= 9 && !strcmp(v[1], "dump")) return dump(v + 2);
    if (n == 5 && !strcmp(v[1], "run")) return run(v + 2);
    if (n >= 3 && !strcmp(v[1], "cmp")) return cmp(n - 2, v + 2);
    if (n == 5 && !strcmp(v[1], "time")) return timeop(v + 2);
    if (n == 7 && !strcmp(v[1], "pp")) return pp(v + 2);
    die("usage"); return 2;
}
