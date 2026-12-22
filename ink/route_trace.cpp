// SPDX-License-Identifier: AGPL-3.0-only
// Records which experts every token selects in every layer visit, for real text, on the CPU (no cache, no GPU).
// out: records of { int32 kind, int32 n_tokens, int32 n_visits, int32 n_used }, then n_tokens ids (int32), then n_visits*n_tokens*n_used uint8
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>
static std::map<int, std::vector<uint8_t>> g_sel; // visit -> n_tokens*n_used
static int g_used = 0;
static bool cb(ggml_tensor * t, bool ask, void *) {
    if (strncmp(t->name, "ffn_moe_topk-", 13) != 0) { return false; }
    if (ask) { return true; }
    const int il = atoi(t->name + 13);
    const int nu = t->ne[0], nt = t->ne[1];
    g_used = nu;
    auto & v = g_sel[il];
    const size_t at = v.size();
    v.resize(at + (size_t) nu*nt);
    std::vector<char> raw(ggml_nbytes(t));
    ggml_backend_tensor_get(t, raw.data(), 0, raw.size());
    for (int i = 0; i < nt; ++i) { for (int j = 0; j < nu; ++j) {
        v[at + (size_t) i*nu + j] = (uint8_t) *(const int32_t *) (raw.data() + i*t->nb[1] + j*t->nb[0]);
    } }
    return true;
}
static std::string slurp(const std::string & p) { std::ifstream f(p); std::stringstream s; s << f.rdbuf(); return s.str(); }
int main(int argc, char ** argv) { // model out n_threads [name file kind(0 text, 1 chat) n_gen]...
    ggml_backend_load_all();
    llama_backend_init();
    auto mp = llama_model_default_params(); mp.n_gpu_layers = 0;
    auto * model = llama_model_load_from_file(argv[1], mp);
    if (!model) { return 1; }
    const auto * vocab = llama_model_get_vocab(model);
    for (int a = 4; a + 3 < argc; a += 4) {
        const std::string name = argv[a]; const int chat = atoi(argv[a + 2]), n_gen = atoi(argv[a + 3]);
        const std::string text = slurp(argv[a + 1]);
        auto cp = llama_context_default_params();
        cp.n_ctx = 10240; cp.n_batch = 512; cp.n_ubatch = 512; cp.n_threads = cp.n_threads_batch = atoi(argv[3]); cp.cb_eval = cb;
        auto * ctx = llama_init_from_model(model, cp);
        if (!ctx) { return 2; }
        std::vector<llama_token> tok(text.size() + 16);
        int n = llama_tokenize(vocab, text.c_str(), text.size(), tok.data(), tok.size(), !chat, true);
        if (n <= 0) { return 3; }
        tok.resize(std::min(n, 8192));
        FILE * f = fopen((std::string(argv[2]) + "/" + name + ".bin").c_str(), "wb");
        auto flush = [&](int kind, const std::vector<llama_token> & ids) {
            const int32_t h[4] = { kind, (int32_t) ids.size(), (int32_t) g_sel.size(), g_used };
            fwrite(h, 4, 4, f); fwrite(ids.data(), 4, ids.size(), f);
            for (auto & kv : g_sel) {
                if (kv.second.size() != ids.size()*(size_t) g_used) { fprintf(stderr, "bad size visit %d\n", kv.first); exit(4); }
                fwrite(kv.second.data(), 1, kv.second.size(), f);
            }
            g_sel.clear();
        };
        const int64_t t0 = ggml_time_us();
        for (size_t i = 0; i < tok.size(); i += 512) {
            std::vector<llama_token> part(tok.begin() + i, tok.begin() + std::min(tok.size(), i + 512));
            if (llama_decode(ctx, llama_batch_get_one(part.data(), part.size()))) { return 5; }
            flush(0, part);
        }
        const int64_t t1 = ggml_time_us();
        auto * smpl = llama_sampler_chain_init(llama_sampler_chain_default_params());
        llama_sampler_chain_add(smpl, llama_sampler_init_top_k(64));
        llama_sampler_chain_add(smpl, llama_sampler_init_temp(0.7f));
        llama_sampler_chain_add(smpl, llama_sampler_init_dist(3407));
        std::string out; int k = 0;
        for (; k < n_gen; ++k) {
            llama_token id = llama_sampler_sample(smpl, ctx, -1);
            if (llama_vocab_is_eog(vocab, id)) { break; }
            char buf[256]; const int m = llama_token_to_piece(vocab, id, buf, sizeof(buf), 0, true); if (m > 0) { out.append(buf, m); }
            std::vector<llama_token> one = { id };
            if (llama_decode(ctx, llama_batch_get_one(one.data(), 1))) { return 6; }
            flush(1, one);
        }
        fclose(f);
        std::ofstream(std::string(argv[2]) + "/" + name + ".txt") << out;
        printf("%s: prompt %zu tokens %.1f s, generated %d in %.1f s\n", name.c_str(), tok.size(), (t1 - t0)/1e6, k, (ggml_time_us() - t1)/1e6); fflush(stdout);
        llama_sampler_free(smpl); llama_free(ctx);
    }
    return 0;
}
