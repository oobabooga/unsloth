// Accuracy of llama.cpp builds: logits of one build against another one. KLM_CPU=1: no GPU device.
// klm ref|arm MODEL PLAN FILE FA UB : logits (ref: written to FILE) or KLD against FILE (arm, printed per position to FILE.TAG)
// PLAN lines: "T TEXTFILE NWIN". A text is tokenized, its first T - NWIN*(NP+ND) tokens are the filler (from file part 1), then NWIN passages
// (file parts 2.., separated by \x01): NP tokens through the prompt path and ND one at a time, all scored. Memory is cleared between lines.
#include "llama.h"
#include "ggml-backend.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>
static const int NP = getenv("KLM_NP") ? atoi(getenv("KLM_NP")) : 2048, ND = getenv("KLM_ND") ? atoi(getenv("KLM_ND")) : 256;
static void die(const std::string & s) { fprintf(stderr, "ERROR %s\n", s.c_str()); exit(3); }
static std::vector<llama_token> tok(const llama_vocab * v, const std::string & s, bool first) {
    std::vector<llama_token> t(s.size() + 16); const int n = llama_tokenize(v, s.data(), (int) s.size(), t.data(), (int) t.size(), first, true); if (n < 0) die("tokenize"); t.resize(n); return t;
}
int main(int argc, char ** a) {
    if (argc < 7) die("usage"); const bool ref = !strcmp(a[1], "ref"); const int fa = atoi(a[5]), ub0 = atoi(a[6]); const char * tag = argc > 7 ? a[7] : "x";
    ggml_backend_load_all(); llama_backend_init(); llama_model_params mp = llama_model_default_params(); mp.n_gpu_layers = 999; static ggml_backend_dev_t nodev[] = { nullptr }; if (getenv("KLM_CPU")) { mp.devices = nodev; mp.n_gpu_layers = 0; }
    const int NB = getenv("KLM_NB") ? atoi(getenv("KLM_NB")) : 2048; llama_model * m = llama_model_load_from_file(a[2], mp); if (!m) die("model");
    const llama_vocab * vo = llama_model_get_vocab(m); const int V = llama_vocab_n_tokens(vo); FILE * f = fopen(a[4], ref ? "wb" : "rb"); if (!f) die("file");
    FILE * pl = fopen(a[3], "r"); if (!pl) die("plan"); int T, nw; char path[1024]; std::vector<float> R((size_t) 256*V); long long pos = 0;
    while (fscanf(pl, "%d %1023s %d", &T, path, &nw) == 3) {
        std::string s; { FILE * t = fopen(path, "rb"); if (!t) die("text"); std::vector<char> b(1 << 20); size_t k; while ((k = fread(b.data(), 1, b.size(), t)) > 0) s.append(b.data(), k); fclose(t); }
        std::vector<std::string> part; size_t p0 = 0; for (size_t p; (p = s.find('\x01', p0)) != std::string::npos; p0 = p + 1) part.push_back(s.substr(p0, p - p0)); part.push_back(s.substr(p0));
        const int W = NP + ND, nf = T - nw*W; if ((int) part.size() < nw + 1 || nf < 1) die("parts");
        std::vector<llama_token> tk = tok(vo, part[0], true); if ((int) tk.size() < nf) die("filler too short: " + std::to_string(tk.size())); tk.resize(nf);
        for (int w = 0; w < nw; ++w) { auto t = tok(vo, part[w + 1], false); if ((int) t.size() < W) die("passage too short: " + std::to_string(t.size())); tk.insert(tk.end(), t.begin(), t.begin() + W); }
        int ub = ref && T > 100000 ? 256 : ub0;
        llama_context_params cp = llama_context_default_params(); cp.n_ctx = T + 16; cp.n_batch = NB; cp.n_ubatch = ub; cp.n_seq_max = 1; cp.swa_full = false; cp.type_k = cp.type_v = getenv("KLM_KVQ8") ? GGML_TYPE_Q8_0 : GGML_TYPE_F16; cp.n_threads = cp.n_threads_batch = getenv("KLM_TH") ? atoi(getenv("KLM_TH")) : 8;
        cp.flash_attn_type = fa ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED; llama_context * x = llama_init_from_model(m, cp); while (!x && ref && ub > 64) { ub /= 2; cp.n_ubatch = ub; x = llama_init_from_model(m, cp); } if (!x) die("context");
        llama_batch b = llama_batch_init(NB, 0, 1); const int64_t t0 = ggml_time_us(); int64_t t1 = t0;
        const auto feed = [&](int i, int n, bool lg) { b.n_tokens = n; for (int j = 0; j < n; ++j) { b.token[j] = tk[i + j]; b.pos[j] = i + j; b.n_seq_id[j] = 1; b.seq_id[j][0] = 0; b.logits[j] = lg; } if (llama_decode(x, b)) die("decode"); };
        const auto score = [&](int i, int n, int w, bool dec) { // n rows of logits: write, or compare with the reference
            if (ref) { for (int j = 0; j < n; ++j) if (fwrite(llama_get_logits_ith(x, j), 4, V, f) != (size_t) V) die("write"); return; }
            for (int c = 0; c < n; c += 256) { const int k = std::min(256, n - c); if (fread(R.data(), 4, (size_t) k*V, f) != (size_t) k*V) die("reference ends"); std::vector<double> kl(k), nr(k), na(k); std::vector<int> same(k); std::vector<const float *> L(k); for (int j = 0; j < k; ++j) L[j] = llama_get_logits_ith(x, c + j);
                std::vector<std::thread> th; const int nt = std::min(k, 14); for (int t = 0; t < nt; ++t) th.emplace_back([&, t] { for (int j = t; j < k; j += nt) { const float * q[2] = { R.data() + (size_t) j*V, L[j] }; double Z[2]; int am[2]; for (int r = 0; r < 2; ++r) { am[r] = (int) (std::max_element(q[r], q[r] + V) - q[r]); const float mx = q[r][am[r]]; double z = 0; for (int v = 0; v < V; ++v) z += exp((double) q[r][v] - mx); Z[r] = log(z) + mx; if (!std::isfinite(Z[r])) die("nan"); }
                    double s = 0; for (int v = 0; v < V; ++v) { const double lp = q[0][v] - Z[0]; if (lp > -40) s += exp(lp)*(lp - (q[1][v] - Z[1])); } { const int at = i + c + j + 1; const llama_token nx = at < (int) tk.size() ? tk[at] : -1; nr[j] = nx < 0 ? 0 : Z[0] - q[0][nx]; na[j] = nx < 0 ? 0 : Z[1] - q[1][nx]; } kl[j] = s; same[j] = am[0] == am[1]; } }); for (auto & t : th) t.join();
                for (int j = 0; j < k; ++j) printf("P %s %d %s %d %d %d %.8f %d %.6f %.6f\n", tag, T, path, w, dec, i + c + j, kl[j], same[j], nr[j], na[j]); } };
        for (int i = 0; i < nf; i += NB) feed(i, std::min(NB, nf - i), false);
        llama_synchronize(x); t1 = ggml_time_us();
        for (int w = 0; w < nw; ++w) { int i = nf + w*W; for (int e = i + NP; i < e;) { const int n = std::min(2048, e - i); feed(i, n, true); score(i, n, w, false); i += n; } for (int j = 0; j < ND; ++j, ++i) { feed(i, 1, true); score(i, 1, w, true); } }
        fprintf(stderr, "KLM %s T %d windows %d ub %d fa %d filler %.0f tok/s, scored part %.1f s\n", tag, T, nw, ub, fa, nf/((t1 - t0)/1e6), (ggml_time_us() - t1)/1e6); llama_batch_free(b); llama_free(x); pos += (long long) nw*W;
    }
    printf("DONE %s %lld positions\n", tag, pos); fclose(f); llama_model_free(m); return 0;
}
