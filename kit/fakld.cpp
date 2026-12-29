// SPDX-License-Identifier: AGPL-3.0-only
// fakld MODEL FA(on|off) UB L N_EVAL TOKENS.bin REF.bin(write|read) : reads texts of L tokens and gives the distribution at the last N_EVAL places. "write" stores the logits, "read" prints KLD(ref || this) and the loss of the true token per text
#include "llama.h"
#include "ggml-backend.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>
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
    llama_context_params cp = llama_context_default_params(); cp.n_ctx = L + 256; cp.n_batch = 2048; cp.n_ubatch = ub; cp.n_seq_max = 1; cp.flash_attn_type = fa ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED; cp.offload_kqv = true;
    llama_context * c = llama_init_from_model(m, cp); if (!c) return 3;
    const int nv = llama_vocab_n_tokens(llama_model_get_vocab(m)); std::vector<int32_t> tk; FILE * f = fopen(argv[6], "rb"); fseek(f, 0, SEEK_END); tk.resize(ftell(f)/4); rewind(f); if (fread(tk.data(), 4, tk.size(), f) != tk.size()) return 4; fclose(f);
    const int T = tk.size()/L; FILE * r = fopen(argv[7], wr ? "wb" : "rb"); if (!r) return 5;
    std::vector<float> ref(nv); std::vector<double> a(nv), b(nv); llama_batch bt = llama_batch_init(2048, 0, 1); double tp = 0; long np = 0;
    for (int t = 0; t < T; t++) {
        const int32_t * x = tk.data() + (size_t) t*L; llama_memory_clear(llama_get_memory(c), true); double kl = 0, nll = 0, nr = 0; int same = 0, k = 0; std::vector<double> ks; const double t0 = now(); double te = 0;
        for (int p = 0; p < L - 1; p += bt.n_tokens) {
            bt.n_tokens = std::min(2048, L - 1 - p); const int first = L - 1 - E;
            for (int i = 0; i < bt.n_tokens; i++) { bt.token[i] = x[p + i]; bt.pos[i] = p + i; bt.n_seq_id[i] = 1; bt.seq_id[i][0] = 0; bt.logits[i] = p + i >= first; }
            if (int rc = llama_decode(c, bt)) { printf("decode rc %d\n", rc); return 6; }
            llama_synchronize(c); te = now();
            for (int i = 0; i < bt.n_tokens; i++) if (bt.logits[i]) {
                const float * l = llama_get_logits_ith(c, i); if (!std::isfinite(l[0])) { printf("NOT FINITE text %d place %d\n", t, p + i); return 7; }
                if (wr) { fwrite(l, 4, nv, r); logsoftmax(l, nv, a); nll -= a[x[p + i + 1]]; k++; continue; }
                if (fread(ref.data(), 4, nv, r) != (size_t) nv) return 8;
                logsoftmax(ref.data(), nv, a); logsoftmax(l, nv, b); double s = 0; for (int j = 0; j < nv; j++) s += std::exp(a[j])*(a[j] - b[j]);
                kl += s; ks.push_back(s); nll -= b[x[p + i + 1]]; nr -= a[x[p + i + 1]]; same += std::max_element(ref.begin(), ref.end()) - ref.begin() == std::max_element(l, l + nv) - l; k++;
            }
        }
        std::sort(ks.begin(), ks.end()); np += L - 1; tp += te - t0;
        printf("ROW text %d n %d kld %.6e median %.6e loss %.6f ref %.6f same %d speed %.1f\n", t, k, kl/k, ks.empty() ? 0.0 : ks[ks.size()/2], nll/k, nr/k, same, (L - 1)/(te - t0)); fflush(stdout);
    }
    printf("SPEED %.1f\nFAKLD DONE\n", np/tp); fclose(r); return 0;
}
