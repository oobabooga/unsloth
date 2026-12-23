// run MODEL TEXT CTX NPROMPT NDECODE FA(0/1) UB OUT | cmp REF OUT DUMP
// logits of the last NPROMPT + NDECODE positions of a CTX long text: NPROMPT through the prompt path, then NDECODE tokens fed one at a time (teacher forced)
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
static void die(const char * s) { fprintf(stderr, "ERROR %s\n", s); exit(3); }
static int run(char ** a) {
    ggml_backend_load_all(); llama_backend_init(); llama_model_params mp = llama_model_default_params(); mp.n_gpu_layers = 999; llama_model * m = llama_model_load_from_file(a[0], mp); if (!m) die("model");
    FILE * tf = fopen(a[1], "rb"); if (!tf) die("text"); std::string s; std::vector<char> buf(1 << 20); size_t k; while ((k = fread(buf.data(), 1, buf.size(), tf)) > 0) s.append(buf.data(), k); fclose(tf);
    const int T = atoi(a[2]), np = atoi(a[3]), nd = atoi(a[4]), fa = atoi(a[5]), ub = atoi(a[6]); const llama_vocab * vo = llama_model_get_vocab(m); const int V = llama_vocab_n_tokens(vo);
    std::vector<llama_token> tk(s.size() + 16); int nt = llama_tokenize(vo, s.data(), (int) s.size(), tk.data(), (int) tk.size(), true, true); if (nt < T + 1) die("text too short"); if (getenv("KL_TAIL")) { tk.erase(tk.begin() + 1, tk.begin() + 1 + (nt - T - 1)); nt = T + 1; } /* keep the start token and the end of the text */
    llama_context_params cp = llama_context_default_params(); cp.n_ctx = T + 16; cp.n_batch = 2048; cp.n_ubatch = ub; cp.n_seq_max = 1; cp.swa_full = false; const char * kv = getenv("KL_KV"); cp.type_k = cp.type_v = kv && !strcmp(kv, "q8_0") ? GGML_TYPE_Q8_0 : GGML_TYPE_F16; cp.n_threads = cp.n_threads_batch = std::max(8, (int) std::thread::hardware_concurrency()/2);
    cp.flash_attn_type = fa ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED; llama_context * x = llama_init_from_model(m, cp); if (!x) die("context");
    FILE * o = fopen(a[7], "wb"); if (!o) die("out"); const int h[4] = {V, np, nd, T}; fwrite(h, 4, 4, o); fwrite(&tk[T - np - nd + 1], 4, np + nd, o);
    llama_batch b = llama_batch_init(2048, 0, 1); const int p1 = T - np - nd, p2 = T - nd; const int64_t t0 = ggml_time_us(); int64_t t1 = t0;
    for (int i = 0; i < T;) {
        const int e = i < p1 ? p1 : i < p2 ? p2 : i + 1, n = std::min(2048, e - i); b.n_tokens = n; if (i == p1) { llama_synchronize(x); t1 = ggml_time_us(); }
        for (int j = 0; j < n; j++) { b.token[j] = tk[i + j]; b.pos[j] = i + j; b.n_seq_id[j] = 1; b.seq_id[j][0] = 0; b.logits[j] = i >= p1; }
        if (llama_decode(x, b)) die("decode"); if (i >= p1) for (int j = 0; j < n; j++) fwrite(llama_get_logits_ith(x, j), 4, V, o); i += n;
    }
    fclose(o); printf("RUN tokens %d, prompt %.1f tok/s, scored %d prompt + %d decode, flash attention %s, micro-batch %d\n", T, p1 / ((t1 - t0) / 1e6), np, nd, fa ? "on" : "off", ub); llama_free(x); llama_model_free(m); return 0;
}
static int cmp(char ** a) {
    FILE * f[2]; int h[2][4]; for (int i = 0; i < 2; i++) { f[i] = fopen(a[i], "rb"); if (!f[i] || fread(h[i], 4, 4, f[i]) != 4) die("file"); } if (memcmp(h[0], h[1], 16)) die("different runs");
    const int V = h[0][0], n = h[0][1] + h[0][2]; std::vector<int> t[2]; for (int i = 0; i < 2; i++) { t[i].resize(n); if ((int) fread(t[i].data(), 4, n, f[i]) != n) die("tokens"); } if (t[0] != t[1]) die("different text");
    std::vector<float> l[2]; l[0].resize(V); l[1].resize(V); std::vector<float> out;
    for (int j = 0; j < n; j++) {
        double Z[2]; int am[2]; float mx[2]; for (int i = 0; i < 2; i++) { if ((int) fread(l[i].data(), 4, V, f[i]) != V) die("logits"); mx[i] = -INFINITY; am[i] = 0; for (int v = 0; v < V; v++) { if (l[i][v] > mx[i]) { mx[i] = l[i][v]; am[i] = v; } } double z = 0; for (int v = 0; v < V; v++) z += exp((double) l[i][v] - mx[i]); Z[i] = log(z) + mx[i]; if (!std::isfinite(Z[i])) die("nan"); }
        double kl = 0; for (int v = 0; v < V; v++) { const double lp = l[0][v] - Z[0]; if (lp > -40) kl += exp(lp) * (lp - (l[1][v] - Z[1])); }
        out.push_back((float) kl); out.push_back(am[0] == am[1]); out.push_back((float) (Z[1] - l[1][t[1][j]])); out.push_back((float) (Z[0] - l[0][t[0][j]]));
    }
    FILE * o = fopen(a[2], "wb"); fwrite(h[0], 4, 4, o); fwrite(out.data(), 4, out.size(), o); fclose(o); return 0;
}
int main(int n, char ** v) { if (n == 10 && !strcmp(v[1], "run")) return run(v + 2); if (n == 5 && !strcmp(v[1], "cmp")) return cmp(v + 2); die("usage"); }
