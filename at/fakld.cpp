// SPDX-License-Identifier: AGPL-3.0-only
// fakld MODEL FA(on|off) UB L N_EVAL TOKENS.bin REF.bin(write|read) : reads texts of L tokens and gives the distribution at the last N_EVAL places. "write" stores the logits, "read" prints KLD(ref || this) and the loss of the true token per text
#include "llama.h"
#include "ggml-backend.h"
#include <algorithm>
#include <array>
#include <map>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

// the 64-bit check of the products weights and values (FAKLD_CHECK=1): 48 places of every "kq" and "kqv" of the last batch of text 0 again in double from the inputs that the card used
struct chk { bool on = false; std::map<std::string, std::vector<std::array<double, 4>>> r; uint32_t x = 1234567; } CK;
static uint32_t rnd() { CK.x ^= CK.x << 13; CK.x ^= CK.x >> 17; CK.x ^= CK.x << 5; return CK.x; }
static float tf32(float f) { uint32_t u; memcpy(&u, &f, 4); if ((u & 0x7f800000) == 0x7f800000) return f; const uint32_t low = u & 0x1fff; u &= ~0x1fffu; if (low > 0x1000 || (low == 0x1000 && (u & 0x2000))) u += 0x2000; memcpy(&f, &u, 4); return f; }
static bool row(const ggml_tensor * t, int64_t i1, int64_t i2, int64_t i3, std::vector<float> & o) {
    const size_t n = t->ne[0], z = ggml_type_size(t->type); if ((t->type != GGML_TYPE_F32 && t->type != GGML_TYPE_F16) || t->nb[0] != z) return false;
    o.resize(n); std::vector<char> b(n*z); ggml_backend_tensor_get(t, b.data(), i1*t->nb[1] + i2*t->nb[2] + i3*t->nb[3], n*z); if (z == 4) memcpy(o.data(), b.data(), n*4); else ggml_fp16_to_fp32_row((const ggml_fp16_t *) b.data(), o.data(), n); return true;
}
static bool on_node(ggml_tensor * t, bool ask, void *) {
    const bool hit = CK.on && t->op == GGML_OP_MUL_MAT && (!strncmp(t->name, "kq-", 3) || !strncmp(t->name, "kqv-", 4)); if (ask || !hit || ggml_nelements(t) == 0) return ask ? hit : true;
    const ggml_tensor * a = t->src[0], * b = t->src[1]; std::vector<float> x, y; char key[96]; snprintf(key, sizeof key, "%s head %d inputs %s %s", t->name[2] == '-' ? "kq " : "kqv", (int) (t->name[2] == '-' ? a->ne[0] : a->ne[1]), ggml_type_name(a->type), ggml_type_name(b->type)); auto & R = CK.r[key];
    for (int i = 0; i < 48; i++) {
        const int64_t p[4] = {rnd() % t->ne[0], rnd() % t->ne[1], rnd() % t->ne[2], rnd() % t->ne[3]}; float c;
        if (!row(a, p[0], p[2]/(b->ne[2]/a->ne[2]), p[3]/(b->ne[3]/a->ne[3]), x) || !row(b, p[1], p[2], p[3], y) || t->type != GGML_TYPE_F32) { CK.r["NOT CHECKED " + std::string(t->name)]; return true; }
        ggml_backend_tensor_get(t, &c, p[0]*t->nb[0] + p[1]*t->nb[1] + p[2]*t->nb[2] + p[3]*t->nb[3], 4); double s = 0, m = 0, s1 = 0, s2 = 0;
        for (size_t j = 0; j < x.size(); j++) { const double q = (double) x[j]*y[j]; s += q; m += std::fabs(q); s1 += (double) tf32(x[j])*tf32(y[j]); s2 += (double) ggml_fp16_to_fp32(ggml_fp32_to_fp16(x[j]))*ggml_fp16_to_fp32(ggml_fp32_to_fp16(y[j])); }
        m = std::max(m, 1e-300); R.push_back({(c - s)/m, (s1 - s)/m, (s2 - s)/m, 0});
    }
    return true;
}
static void report() {
    for (auto & k : CK.r) { double q[3] = {0, 0, 0}, mx = 0; for (auto & v : k.second) { for (int j = 0; j < 3; j++) q[j] += v[j]*v[j]; mx = std::max(mx, std::fabs(v[0])); } const double n = std::max<size_t>(1, k.second.size()); for (double & v : q) v = std::sqrt(v/n);
        printf("CHECK64 %s | places %zu | error of the card rms %.3e largest %.3e | inputs rounded to TF32 would give %.3e, to F16 %.3e | card / TF32 %.4f\n", k.first.c_str(), k.second.size(), q[0], mx, q[1], q[2], q[0]/std::max(1e-300, q[1])); }
}
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static void logsoftmax(const float * x, int n, std::vector<double> & o) {
    double m = -1e300, s = 0; for (int i = 0; i < n; i++) m = std::max(m, (double) x[i]);
    for (int i = 0; i < n; i++) s += std::exp(x[i] - m);
    s = std::log(s) + m; for (int i = 0; i < n; i++) o[i] = x[i] - s;
}
int main(int argc, char ** argv) {
    if (argc == 4 && !strcmp(argv[2], "tok")) { // MODEL tok FILE: the token ids of a text
        ggml_backend_load_all(); llama_model_params mp = llama_model_default_params(); mp.vocab_only = true; llama_log_set([](ggml_log_level, const char *, void *) {}, nullptr); llama_model * m = llama_model_load_from_file(argv[1], mp); if (!m) return 2;
        std::string s; FILE * f = fopen(argv[3], "rb"); if (!f) return 4; char buf[65536]; for (size_t n; (n = fread(buf, 1, sizeof buf, f)) > 0;) s.append(buf, n); fclose(f);
        std::vector<llama_token> t(s.size() + 8); const int n = llama_tokenize(llama_model_get_vocab(m), s.data(), s.size(), t.data(), t.size(), false, false); for (int i = 0; i < n; i++) printf("%d ", t[i]); return n > 0 ? 0 : 5;
    }
    if (argc < 9) return 1;
    llama_log_set([](ggml_log_level l, const char * t, void *) { if (l == GGML_LOG_LEVEL_ERROR || getenv("FAKLD_LOG")) fputs(t, stderr); }, nullptr);
    const bool fa = !strcmp(argv[2], "on"), wr = !strcmp(argv[8], "write"); const int ub = atoi(argv[3]), L = atoi(argv[4]), E = atoi(argv[5]);
    ggml_backend_load_all(); llama_backend_init(); llama_model_params mp = llama_model_default_params(); mp.n_gpu_layers = 999; llama_model * m = llama_model_load_from_file(argv[1], mp); if (!m) return 2;
    llama_context_params cp = llama_context_default_params(); cp.n_ctx = L + 256; cp.n_batch = 2048; cp.n_ubatch = ub; cp.n_seq_max = 1; cp.flash_attn_type = fa ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED; cp.offload_kqv = true; if (getenv("FAKLD_CHECK")) cp.cb_eval = on_node;
    llama_context * c = llama_init_from_model(m, cp); if (!c) return 3;
    const int nv = llama_vocab_n_tokens(llama_model_get_vocab(m)); std::vector<int32_t> tk; FILE * f = fopen(argv[6], "rb"); fseek(f, 0, SEEK_END); tk.resize(ftell(f)/4); rewind(f); if (fread(tk.data(), 4, tk.size(), f) != tk.size()) return 4; fclose(f);
    const int T = tk.size()/L; FILE * r = fopen(argv[7], wr ? "wb" : "rb"); if (!r) return 5;
    std::vector<float> ref(nv); std::vector<double> a(nv), b(nv); llama_batch bt = llama_batch_init(2048, 0, 1); double tp = 0; long np = 0;
    for (int t = 0; t < T; t++) {
        const int32_t * x = tk.data() + (size_t) t*L; llama_memory_clear(llama_get_memory(c), true); double kl = 0, nll = 0, nr = 0; int same = 0, k = 0; std::vector<double> ks; const double t0 = now(); double te = 0;
        for (int p = 0; p < L - 1; p += bt.n_tokens) {
            bt.n_tokens = std::min(2048, L - 1 - p); const int first = L - 1 - E;
            for (int i = 0; i < bt.n_tokens; i++) { bt.token[i] = x[p + i]; bt.pos[i] = p + i; bt.n_seq_id[i] = 1; bt.seq_id[i][0] = 0; bt.logits[i] = p + i >= first; }
            CK.on = getenv("FAKLD_CHECK") && !t && p + bt.n_tokens >= L - 1;
            if (int rc = llama_decode(c, bt)) { printf("decode rc %d\n", rc); return 6; }
            llama_synchronize(c); te = now();
            for (int i = 0; i < bt.n_tokens; i++) if (bt.logits[i]) {
                const float * l = llama_get_logits_ith(c, i); if (!std::isfinite(l[0])) { static int nf = 0; if (nf++ < 4) printf("NOT FINITE text %d place %d\n", t, p + i); if (wr) return 7; if (fread(ref.data(), 4, nv, r) != (size_t) nv) return 8; continue; }
                if (wr) { fwrite(l, 4, nv, r); logsoftmax(l, nv, a); nll -= a[x[p + i + 1]]; k++; continue; }
                if (fread(ref.data(), 4, nv, r) != (size_t) nv) return 8;
                logsoftmax(ref.data(), nv, a); logsoftmax(l, nv, b); double s = 0; for (int j = 0; j < nv; j++) s += std::exp(a[j])*(a[j] - b[j]);
                kl += s; ks.push_back(s); nll -= b[x[p + i + 1]]; nr -= a[x[p + i + 1]]; same += std::max_element(ref.begin(), ref.end()) - ref.begin() == std::max_element(l, l + nv) - l; k++;
            }
        }
        std::sort(ks.begin(), ks.end()); np += L - 1; tp += te - t0;
        printf("ROW text %d n %d kld %.6e median %.6e loss %.6f ref %.6f same %d speed %.1f moved %d\n", t, k, kl/k, ks.empty() ? 0.0 : ks[ks.size()/2], nll/k, nr/k, same, (L - 1)/(te - t0), (int) std::count_if(ks.begin(), ks.end(), [](double x) { return std::fabs(x) > 1e-12; })); fflush(stdout);
    }
    report(); printf("SPEED %.1f\nFAKLD DONE\n", np/tp); fclose(r); return 0;
}
