// SPDX-License-Identifier: AGPL-3.0-only
// poison MODEL N : does a removed chat with NaN rows break the next chat? A clean text of N tokens is read before and after a chat whose tokens from N - 20 on are NaN embeddings.
#include "llama.h"
#include "ggml-backend.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

static llama_context * lc; static int n_vocab, n_embd; static const int UB = 512;

static bool feed(const std::vector<llama_token> & t, int p0, int n, bool bad, int seq) {   // n tokens from position p0 on, as text or as NaN embeddings
    for (int i = 0; i < n; i += UB) {
        const int k = std::min(UB, n - i); llama_batch b = llama_batch_init(k, bad ? n_embd : 0, 1); b.n_tokens = k;
        for (int j = 0; j < k; j++) { if (!bad) b.token[j] = t[p0 + i + j]; b.pos[j] = p0 + i + j; b.n_seq_id[j] = 1; b.seq_id[j][0] = seq; b.logits[j] = i + j == n - 1; }
        if (bad) for (int j = 0; j < k * n_embd; j++) b.embd[j] = std::numeric_limits<float>::quiet_NaN();
        const int r = llama_decode(lc, b); llama_batch_free(b); if (r) { printf("decode %d\n", r); return false; }
    }
    return true;
}

static std::vector<float> logits() { const float * l = llama_get_logits_ith(lc, -1); return std::vector<float>(l, l + n_vocab); }
static size_t nans(const std::vector<float> & v) { size_t c = 0; for (float x : v) c += !std::isfinite(x); return c; }

int main(int argc, char ** argv) {
    if (argc < 3) return 2;
    const int N = atoi(argv[2]); ggml_backend_load_all(); llama_backend_init();
    auto mp = llama_model_default_params(); mp.n_gpu_layers = getenv("NGL") ? atoi(getenv("NGL")) : -1; llama_model * m = llama_model_load_from_file(argv[1], mp); if (!m) return 3;
    auto cp = llama_context_default_params(); cp.n_ctx = 8192; cp.n_batch = 2048; cp.n_ubatch = UB; cp.n_seq_max = 2; cp.kv_unified = true; cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED; cp.n_threads = cp.n_threads_batch = 16;
    lc = llama_init_from_model(m, cp); if (!lc) return 4; n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(m)); n_embd = llama_model_n_embd_inp(m);
    std::vector<llama_token> t(N + 64); unsigned s = 12345; for (auto & x : t) { s = s * 1103515245u + 12345u; x = 1000 + (s >> 8) % 20000; }
    auto * mem = llama_get_memory(lc); auto clean = [&](int seq) { llama_memory_seq_rm(mem, seq, -1, -1); return feed(t, 0, N, false, seq) ? logits() : std::vector<float>(n_vocab, NAN); };
    auto a = clean(0); auto a2 = clean(0); llama_memory_seq_rm(mem, 0, -1, -1);
    if (!feed(t, 0, N - 20, false, 0) || !feed(t, N - 20, 64, true, 0)) return 5;
    auto x = logits(); llama_memory_seq_rm(mem, 0, -1, -1);
    auto b = clean(0); llama_memory_clear(mem, true); auto c = clean(0);
    printf("VERDICT poison N %d: clean chat %zu bad logits, again %zu (same bits: %d) | chat with NaN %zu | NEXT CLEAN CHAT %zu bad logits of %d%s | after a clear of the data %zu\n", N, nans(a), nans(a2), a == a2, nans(x), nans(b), n_vocab, nans(b) ? "  <- POISONED" : a == b ? " (same bits as before)" : " (finite, other bits)", nans(c)); fflush(stdout); std::_Exit(0);
}
