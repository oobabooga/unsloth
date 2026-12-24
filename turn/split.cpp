// split.cpp: row 684. The same tokens, one context per arm, fed with another split of the steps. First arm = reference.
// usage: split MODEL IDS.bin SKIP N STRIDE arm [arm ...]   arm = name:chunk:ubatch:kv(f16|f32|q8):fa(0|1):eps:threads:trace(0|1)
//   chunk: tokens per llama_decode, 0 = random 1..700, -k = steps of 1 to 8 that begin at k; -100 = many short chats: every 32 tokens a new one, 23 in one step, then one by one; -101 = the same as 13 + 6 + 4; eps: size of a random vector added to the residual after layer 1 (noise control)
//   NSEQ=n: n sequences in the context; MIX=k: k tokens of another text in the same steps (sequence 1)
//   REF_SAVE=f: keep the logits of the first arm; REF_LOAD=f: compare every arm with those
//   ids: 20 byte header "_tokens_" + 3 ints, then int32 tokens; IDS = "rand:V" draws tokens below V
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <vector>
struct arm { std::string name; int chunk, ub; std::string kv; int fa; float eps; int thr, trace; };
struct cap { // what one arm did
    int pos0 = 0, n = 0; std::map<std::string, std::vector<int>> sets; std::map<std::string, int> k; std::map<std::string, std::vector<float>> hid; std::map<std::string, int> hw;
    int n_total = 0, hstride = 32; bool on = false; std::vector<uint8_t> buf;
};
static bool cb(ggml_tensor * t, bool ask, void * u) {
    cap & c = *(cap *) u; if (!c.on) return false;
    const bool set = !strncmp(t->name, "ffn_moe_topk-", 13) || !strncmp(t->name, "indexer_top_k-", 14), hid = !strncmp(t->name, "l_last-", 7);
    if (ask) return set || hid;
    if (set) {
        const int k = t->ne[0], n = t->ne[1]; if (n != c.n) return true;
        auto & v = c.sets[t->name]; int & kk = c.k[t->name]; if (kk && kk != k) { // the pool list grows: keep the largest k
            std::vector<int> w((size_t) std::max(k, kk) * c.n_total, -1); const int m = std::max(k, kk); if (m != kk) { for (int p = 0; p < c.pos0; ++p) for (int i = 0; i < kk; ++i) w[(size_t) p*m + i] = v[(size_t) p*kk + i]; v = w; kk = m; } }
        if (!kk) { kk = k; v.assign((size_t) k * c.n_total, -1); }
        std::vector<int> row(k);
        for (int i = 0; i < n; ++i) { ggml_backend_tensor_get(t, row.data(), i*t->nb[1], k*sizeof(int)); std::sort(row.begin(), row.end()); std::copy(row.begin(), row.end(), v.begin() + (size_t) (c.pos0 + i)*kk); }
    } else if (hid && t->type == GGML_TYPE_F32) {
        const int w = t->ne[0]*t->ne[1], n = t->ne[2]; if (n != c.n) return true;
        auto & v = c.hid[t->name]; c.hw[t->name] = w; if (v.empty()) v.assign((size_t) (c.n_total/c.hstride)*w, 0);
        std::vector<float> row(t->ne[0]);
        for (int i = 0; i < n; ++i) { const int p = c.pos0 + i; if (p % c.hstride != c.hstride - 1 || p/c.hstride >= c.n_total/c.hstride) continue;
            for (int j = 0; j < t->ne[1]; ++j) { ggml_backend_tensor_get(t, row.data(), i*t->nb[2] + j*t->nb[1], t->ne[0]*4); std::copy(row.begin(), row.end(), v.begin() + (size_t) (p/c.hstride)*w + j*t->ne[0]); } }
    }
    return true;
}
int main(int argc, char ** argv) {
    setvbuf(stdout, nullptr, _IOLBF, 0); if (argc < 7) return 2;
    const int skip = atoi(argv[3]), N = atoi(argv[4]), S = atoi(argv[5]); std::vector<llama_token> ids(N);
    llama_backend_init(); ggml_backend_load_all();
    llama_model_params mp = llama_model_default_params(); mp.n_gpu_layers = getenv("NGL") ? atoi(getenv("NGL")) : 0;
    const int MOE = getenv("MOEMIB") ? atoi(getenv("MOEMIB")) : 0; llama_model_tensor_buft_override ov[2] = {{"\\.ffn_(up|down|gate|gate_up)_(ch|)exps", ggml_backend_dev_buffer_type(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU))}, {nullptr, nullptr}}; if (MOE) mp.tensor_buft_overrides = ov; // MOEMIB=n: experts in host memory, expert cache of n MiB
    llama_model * m = llama_model_load_from_file(argv[1], mp); if (!m) { puts("NO MODEL"); return 3; }
    const int V = llama_vocab_n_tokens(llama_model_get_vocab(m)), E = llama_model_n_embd(m), L = llama_model_n_layer(m);
    if (!strncmp(argv[2], "rand:", 5)) { std::mt19937 g(7); for (auto & t : ids) t = 1 + g() % (atoi(argv[2] + 5) - 1); }
    else { FILE * f = fopen(argv[2], "rb"); if (!f || fseek(f, 20 + 4L*skip, SEEK_SET) || fread(ids.data(), 4, N, f) != (size_t) N) { puts("NO IDS"); return 3; } fclose(f); }
    printf("model n_embd %d layers %d vocab %d, %d tokens, logits of every %dth\n", E, L, V, N, S);
    const int NQ = getenv("NSEQ") ? atoi(getenv("NSEQ")) : 1, MIX = getenv("MIX") ? atoi(getenv("MIX")) : 0; // MIX=k: every step also carries k tokens of a second text in sequence 1
    std::vector<float> ref; cap cref; bool have_ref = false; const int NP = N / S;
    for (int a = 6; a < argc; ++a) {
        arm A; char nm[64], kv[16]; if (sscanf(argv[a], "%63[^:]:%d:%d:%15[^:]:%d:%f:%d:%d", nm, &A.chunk, &A.ub, kv, &A.fa, &A.eps, &A.thr, &A.trace) != 8) { printf("BAD ARM %s\n", argv[a]); return 2; } A.name = nm; A.kv = kv;
        cap c; c.n_total = N; c.on = A.trace;
        llama_context_params p = llama_context_default_params(); p.n_ctx = N + 256; p.n_batch = std::max(A.chunk > 0 ? A.chunk : 700, A.ub) + MIX; p.n_ubatch = A.ub; p.n_seq_max = NQ; p.kv_unified = getenv("UNI") == nullptr || atoi(getenv("UNI")); if (NQ > 1) p.n_ctx = NQ*(N + 256); p.n_threads = p.n_threads_batch = A.thr; p.no_perf = true; p.moe_cache_size = (size_t) MOE << 20;
        p.type_k = p.type_v = A.kv == "f32" ? GGML_TYPE_F32 : A.kv == "q8" ? GGML_TYPE_Q8_0 : GGML_TYPE_F16; p.flash_attn_type = A.fa ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;
        if (A.trace) { p.cb_eval = cb; p.cb_eval_user_data = &c; }
        llama_context * x = llama_init_from_model(m, p); if (!x) { printf("ARM %s NO CONTEXT\n", nm); return 3; }
        if (A.eps != 0) { std::mt19937 g(99); std::normal_distribution<float> d(0, A.eps); std::vector<float> v((size_t) E*(L - 1), 0.f); for (int i = 0; i < E; ++i) v[i] = d(g); // layer 1 only
            if (llama_set_adapter_cvec(x, v.data(), v.size(), E, 1, 1)) { puts("NO CVEC"); return 3; } }
        std::vector<float> out((size_t) NP*V); auto t0 = std::chrono::steady_clock::now(); std::mt19937 g(5); llama_batch b = llama_batch_init(std::max(A.chunk, 700) + MIX, 0, 1); int steps = 0, q2 = 0;
        for (int i = 0; i < N;) { const int w = i % 32; if (A.chunk <= -100 && w == 0) llama_memory_clear(llama_get_memory(x), true);
            int n = A.chunk == -100 ? (w ? 1 : 23) : A.chunk == -101 ? (w == 0 ? 13 : w == 13 ? 6 : w == 19 ? 4 : 1) : A.chunk > 0 ? A.chunk : A.chunk < 0 ? 1 + (steps*5 - A.chunk) % 8 : 1 + g() % 700; n = std::min(n, N - i); b.n_tokens = n;
            for (int j = 0; j < n; ++j) { b.token[j] = ids[i + j]; b.pos[j] = A.chunk <= -100 ? w + j : i + j; b.n_seq_id[j] = 1; b.seq_id[j][0] = 0; b.logits[j] = 1; }
            for (int j = 0; j < MIX && q2 < N; ++j, ++q2) { const int z = b.n_tokens++; b.token[z] = ids[(q2*7 + 3) % N]; b.pos[z] = q2; b.n_seq_id[z] = 1; b.seq_id[z][0] = 1; b.logits[z] = 1; }
            if (A.trace && n > A.ub) { puts("trace needs chunk <= ubatch"); return 2; }
            c.pos0 = i; c.n = n; if (llama_decode(x, b)) { printf("ARM %s DECODE FAILED at %d\n", nm, i); return 4; } ++steps;
            for (int j = 0; j < n; ++j) if ((i + j) % S == S - 1 && (i + j)/S < NP) memcpy(&out[(size_t) ((i + j)/S)*V], llama_get_logits_ith(x, j), 4L*V);
            i += n; }
        llama_batch_free(b); llama_free(x); const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (!have_ref && getenv("REF_LOAD")) { FILE * f = fopen(getenv("REF_LOAD"), "rb"); ref.resize(out.size()); if (!f || fread(ref.data(), 4, ref.size(), f) != ref.size()) { puts("BAD REF"); return 3; } fclose(f); have_ref = true; printf("reference: %s\n", getenv("REF_LOAD")); }
        if (!have_ref) { double nll = 0; int cn = 0; for (int q = 0; q < NP; ++q) { const int pp = q*S + S - 1; if (pp + 1 >= N) continue; const float * l = &out[(size_t) q*V]; double mx = *std::max_element(l, l + V), z = 0; for (int i = 0; i < V; ++i) z += exp(l[i] - mx); nll -= l[ids[pp + 1]] - mx - log(z); ++cn; }
            printf("ARM %-10s REFERENCE %s steps %d %.0f s, mean NLL %.4f\n", nm, argv[a], steps, sec, nll/cn); ref.swap(out); cref = std::move(c); have_ref = true; if (getenv("REF_SAVE")) { FILE * f = fopen(getenv("REF_SAVE"), "wb"); fwrite(ref.data(), 4, ref.size(), f); fclose(f); } continue; }
        // KL(ref || arm), split at the selection budget of 2,048 tokens and in quarters
        std::vector<double> kl(NP); std::vector<int> dif(NP); double mxd = 0, nll = 0; int cn = 0;
        for (int q = 0; q < NP; ++q) { const float * r = &ref[(size_t) q*V], * l = &out[(size_t) q*V]; const int ar = std::max_element(r, r + V) - r, al = std::max_element(l, l + V) - l; double zr = 0, zl = 0, s = 0; const double mr = r[ar], ml = l[al];
            for (int i = 0; i < V; ++i) { zr += exp(r[i] - mr); zl += exp(l[i] - ml); mxd = std::max(mxd, (double) fabsf(r[i] - l[i])); } const double lr = mr + log(zr), ll = ml + log(zl);
            for (int i = 0; i < V; ++i) { const double pr = r[i] - lr; if (pr > -40) s += exp(pr)*(pr - (l[i] - ll)); } kl[q] = s; dif[q] = ar != al; const int pp = q*S + S - 1; if (pp + 1 < N) { nll -= l[ids[pp + 1]] - ll; ++cn; } }
        auto part = [&](int p0, int p1) { double s = 0; int d = 0, n = 0; std::vector<double> v; for (int q = 0; q < NP; ++q) { const int pp = q*S + S - 1; if (pp >= p0 && pp < p1) { s += kl[q]; d += dif[q]; ++n; v.push_back(kl[q]); } } if (!n) return; std::sort(v.begin(), v.end());
            printf("    pos %5d-%-5d KL mean %.3e median %.3e max %.3e  other top token %5.2f%% of %d\n", p0, p1, s/n, v[n/2], v.back(), 100.0*d/n, n); };
        printf("ARM %-10s %s steps %d %.0f s, largest logit difference %.3e, mean NLL %.4f\n", nm, argv[a], steps, sec, mxd, nll/cn); part(0, 128); part(0, 512); part(512, 2048); part(2048, N); part(0, N);
        if (A.trace && !cref.sets.empty()) for (const char * pre : {"ffn_moe_topk-", "indexer_top_k-"}) { printf("    %s changed sets %% by layer:", pre); long all = 0, ch = 0;
            for (int il = 0; il < L; ++il) { const std::string key = pre + std::to_string(il); auto it = c.sets.find(key); auto ir = cref.sets.find(key); if (it == c.sets.end() || ir == cref.sets.end()) continue; const int k1 = c.k[key], k0 = cref.k[key]; long n = 0, d = 0;
                const bool idx = pre[0] == 'i'; for (int q = 0; q < N; ++q) { if (idx && (k0 != k1 || q + 1 < 4*k1 + 4)) continue; ++n; d += k0 != k1 || memcmp(&it->second[(size_t) q*k1], &ir->second[(size_t) q*k0], 4L*k1); } all += n; ch += d; if (n) printf(" %.2f", 100.0*d/n); }
            printf(" | all %.3f%% of %ld\n", all ? 100.0*ch/all : 0.0, all); }
        if (A.trace && !cref.hid.empty()) { printf("    residual after each layer, median relative difference:"); for (int il = 0; il < L; ++il) { const std::string key = "l_last-" + std::to_string(il); auto it = c.hid.find(key); auto ir = cref.hid.find(key); if (it == c.hid.end() || ir == cref.hid.end()) continue; const int w = c.hw[key]; std::vector<double> v;
                for (size_t q = 0; q*w < it->second.size(); ++q) { double d = 0, n = 0; for (int i = 0; i < w; ++i) { const double e = it->second[q*w + i] - ir->second[q*w + i], y = ir->second[q*w + i]; d += e*e; n += y*y; } v.push_back(sqrt(d/(n + 1e-30))); } std::sort(v.begin(), v.end()); printf(" %.1e", v[v.size()/2]); } printf("\n"); }
    }
    llama_model_free(m); puts("SPLIT DONE"); return 0;
}
