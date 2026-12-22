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
struct rec { char name[64] = {0}; char op[GGML_MAX_OP_PARAMS] = {0}; tns t[5]; }; // q k v mask out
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
    for (int i = 4; i < GGML_MAX_SRC; i++) if (t->src[i]) die("unexpected source " + std::to_string(i));
    r.t[4] = grab(t); put(c.f, r); c.n++; return true;
}
static int dump(char ** a) {
    llama_backend_init(); llama_model_params mp = llama_model_default_params(); mp.n_gpu_layers = getenv("FA_NGL") ? atoi(getenv("FA_NGL")) : 99;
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
static int run(char ** a) {
    ggml_backend_load_all(); ggml_backend_dev_t dev = ggml_backend_dev_by_name(a[0]); if (!dev) die("device"); ggml_backend_t be = ggml_backend_dev_init(dev, nullptr); FILE * f = fopen(a[1], "rb"), * o = fopen(a[2], "wb"); if (!f || !o) die("file"); rec r;
    while (get(f, r)) {
        ggml_init_params ip = {ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true}; ggml_context * c = ggml_init(ip); ggml_tensor * t[4];
        for (int i = 0; i < 4; i++) t[i] = ggml_new_tensor(c, (ggml_type) r.t[i].type, 4, r.t[i].ne);
        ggml_tensor * y = ggml_flash_attn_ext(c, t[0], t[1], t[2], t[3], 1.0f, 0.0f, 0.0f); memcpy(y->op_params, r.op, sizeof(r.op)); ggml_cgraph * g = ggml_new_graph(c); ggml_build_forward_expand(g, y);
        if (!ggml_backend_dev_supports_op(dev, y)) die("not supported"); ggml_backend_buffer_t b = ggml_backend_alloc_ctx_tensors(c, be); if (!b) die("alloc");
        for (int i = 0; i < 4; i++) ggml_backend_tensor_set(t[i], r.t[i].d.data(), 0, r.t[i].d.size());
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
static inline float h16(float x) { return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtps_ph(_mm_set_ss(x), 0))); }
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
static int cmp(int na, char ** a) {
    FILE * f = fopen(a[0], "rb"); if (!f) die("in"); std::vector<std::pair<std::string, FILE *>> arms; rec r;
    for (int i = 1; i < na; i++) { std::string s = a[i]; const size_t p = s.find('='); FILE * o = fopen(s.substr(p + 1).c_str(), "rb"); if (!o) die(s); arms.push_back({s.substr(0, p), o}); }
    while (get(f, r)) {
        const int64_t D = r.t[1].ne[0], DV = r.t[2].ne[0], nk = r.t[1].ne[1], Hk = r.t[1].ne[2], nq = r.t[0].ne[1], H = r.t[0].ne[2], gq = H / Hk, nm = r.t[3].ne[0]; float scale, cap; memcpy(&scale, r.op, 4); memcpy(&cap, r.op + 8, 4);
        const std::vector<float> Q = f32(r.t[0]), K = f32(r.t[1]), V = f32(r.t[2]), M = f32(r.t[3]); std::vector<double> ref(DV * H * nq); std::vector<float> eq(ref.size()), ep(ref.size()), ea(ref.size()), eall(ref.size()), e0(ref.size());
        std::vector<double> lost(H * nq); const int nt = std::max(1u, std::min(32u, std::thread::hardware_concurrency())); std::vector<std::thread> th;
        for (int it = 0; it < nt; it++) th.emplace_back([&, it] {
            std::vector<double> kq(nk), y(DV); std::vector<char> on(nk); std::vector<float> kqh(nk), p(nk), ph(nk), ya(DV), yb(DV), yc(DV), yd(DV), ye(DV), yq(DV), s(DV), sh(DV), qh(D);
            for (int64_t w = it; w < H * nq; w += nt) {
                const int64_t h = w % H, q = w / H, hk = h / gq; const float * qv = &Q[(h * nq + q) * D], * mv = &M[(q) * nm]; const float * k0 = &K[hk * nk * D], * v0 = &V[hk * nk * DV]; double mx = -1e300, mh = -1e300;
                for (int64_t i = 0; i < D; i++) qh[i] = h16(h16(qv[i]) * h16(scale));
                for (int64_t j = 0; j < nk; j++) {
                    on[j] = mv[j] > -1e8f; if (!on[j]) continue;
                    double z = 0; float zh = 0; const float * kv = k0 + j * D; for (int64_t i = 0; i < D; i++) { z += (double) kv[i] * qv[i]; } for (int64_t i = 0; i < D; i++) { zh += kv[i] * qh[i]; }
                    z *= scale; if (cap != 0.0f) { z = cap * tanh(z / cap); zh = cap * tanhf(zh / cap); } z += mv[j]; zh += mv[j]; kq[j] = z; kqh[j] = zh; mx = std::max(mx, z); mh = std::max(mh, (double) zh);
                }
                double sum = 0, sumh = 0, lo = 0; std::fill(y.begin(), y.end(), 0.0); for (auto * v : {&ya, &yb, &yc, &yd, &ye, &yq}) std::fill(v->begin(), v->end(), 0.0f);
                const double off = 3.0 * 0.6931; float sumqh = 0;
                for (int64_t j0 = 0; j0 < nk; j0 += 16) {
                    std::fill(s.begin(), s.end(), 0.0f); std::fill(sh.begin(), sh.end(), 0.0f);
                    for (int64_t j = j0; j < std::min(nk, j0 + 16); j++) {
                        if (!on[j]) continue; const double P = exp(kq[j] - mx); const float Ps = (float) (P * 0.125018), Pr = h16(Ps), Pq = (float) exp(kqh[j] - mh); const float * v = v0 + j * DV; sum += P; lo += Ps - Pr; sumqh += Pq;
                        for (int64_t i = 0; i < DV; i++) y[i] += P * v[i];
                        for (int64_t i = 0; i < DV; i++) { ya[i] += Pr * v[i]; yq[i] += Pq * v[i]; s[i] += Ps * v[i]; sh[i] += Pr * v[i]; }
                    }
                    for (int64_t i = 0; i < DV; i++) { yb[i] += s[i]; yc[i] += sh[i]; } h16v(yb.data(), DV); h16v(yc.data(), DV);
                }
                (void) sumh; (void) off; const size_t o = (size_t) w * DV; lost[w] = lo / (sum * 0.125018); const float n8 = (float) (sum * 0.125018);
                for (int64_t i = 0; i < DV; i++) { ref[o + i] = y[i] / sum; ep[o + i] = ya[i] / n8; ea[o + i] = yb[i] / n8; eall[o + i] = yc[i] / n8; eq[o + i] = yq[i] / sumqh; }
            }
        });
        for (auto & t : th) t.join();
        double l = 0, lm = 0; for (double x : lost) { l += x; lm = std::max(lm, x); }
        printf("OP %s D=%lld heads=%lld/%lld nq=%lld nkv=%lld K=%s scale=%g softcap=%g weight lost to fp16: mean %+.2e max %+.2e\n", r.name, (long long) D, (long long) H, (long long) Hk, (long long) nq, (long long) nk, ggml_type_name((ggml_type) r.t[1].type), scale, cap, l / lost.size(), lm);
        stats(r.name, "emulated: Q in fp16", ref, eq, nullptr, DV, H, nq); stats(r.name, "emulated: weights in fp16", ref, ep, nullptr, DV, H, nq); stats(r.name, "emulated: fp16 accumulator", ref, ea, nullptr, DV, H, nq); stats(r.name, "emulated: both", ref, eall, nullptr, DV, H, nq);
        stats(r.name, "in the model graph", ref, f32(r.t[4]), &eall, DV, H, nq);
        for (auto & p : arms) { uint64_t n = 0; if (fread(&n, 8, 1, p.second) != 1) die("arm " + p.first); std::vector<float> o(n / 4); if (fread(o.data(), 1, n, p.second) != n) die("arm"); stats(r.name, p.first.c_str(), ref, o, &eall, DV, H, nq); }
        fflush(stdout);
    }
    return 0;
}
int main(int n, char ** v) {
    if (n >= 9 && !strcmp(v[1], "dump")) return dump(v + 2);
    if (n == 5 && !strcmp(v[1], "run")) return run(v + 2);
    if (n >= 3 && !strcmp(v[1], "cmp")) return cmp(n - 2, v + 2);
    die("usage"); return 2;
}
