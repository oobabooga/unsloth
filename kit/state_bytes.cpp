// SPDX-License-Identifier: AGPL-3.0-only
// state_bytes MODEL N BIG : row 1206. A chat is saved and loaded N times through the pinned buffer (ordinary memory) while a second chat writes in a context of its own, and a
// third one in the same context has work under way. Every saved and every loaded state is compared byte for byte with a direct copy (into pinned memory, which skips the buffer).
#include "ggml-backend.h"
#include "llama.h"
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>
static std::atomic<int> engaged{0}, to_host{0}, to_card{0}; static long ref_staged = 0;
static void log_cb(ggml_log_level l, const char * t, void *) { if (strstr(t, "through a pinned buffer")) { if (engaged++ < 4) fputs(t, stdout); (strstr(t, "to the host") ? to_host : to_card)++; } else if (l == GGML_LOG_LEVEL_ERROR) { fputs(t, stdout); } }
static void stop(const char * s) { printf("STOP %s\n", s); fflush(stdout); _Exit(3); }
static bool add(llama_context * c, llama_seq_id s, int n, uint32_t seed, int n_vocab) {
    llama_batch_ext * b = llama_batch_ext_init(c); uint32_t x = seed*2654435761u + 12345; bool ok = true; const llama_pos p0 = llama_memory_seq_pos_max(llama_get_memory(c), s) + 1;
    for (int i = 0; i < n && ok;) { llama_batch_ext_clear(b); for (int k = 0; k < 512 && i < n; ++k, ++i) { x = x*1664525u + 1013904223u; const int32_t at = llama_batch_ext_add_token(b, s, n_vocab/50 + (int) ((x >> 8) % (uint32_t) (n_vocab*9/10 > 60000 ? 60000 : n_vocab*9/10))); const llama_pos p = p0 + i; llama_batch_ext_set_pos(b, at, &p); } ok = llama_process(c, LLAMA_PROCESS_TYPE_DECODE, b) == 0; }
    llama_batch_ext_free(b); return ok;
}
static long differ(const uint8_t * a, const uint8_t * b, size_t n) { if (memcmp(a, b, n) == 0) return 0; long d = 0; size_t first = n; for (size_t i = 0; i < n; ++i) if (a[i] != b[i]) { d++; if (first == n) first = i; } printf("  first different byte %zu of %zu, %ld in all\n", first, n, d); return d; }
int main(int argc, char ** argv) {
    if (argc < 4) return 2;
    int N = 0, BIG = 0; for (const char * p = argv[2]; *p; ++p) N = N*10 + (*p - '0'); for (const char * p = argv[3]; *p; ++p) BIG = BIG*10 + (*p - '0');
    llama_log_set(log_cb, nullptr); ggml_backend_load_all(); llama_backend_init();
    const bool dry = getenv("DRY_CPU") != nullptr; ggml_backend_dev_t dev = ggml_backend_dev_by_type(dry ? GGML_BACKEND_DEVICE_TYPE_CPU : GGML_BACKEND_DEVICE_TYPE_GPU); if (!dev && !dry) dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_IGPU); // a card in the processor
    if (!dev) { for (size_t i = 0; i < ggml_backend_dev_count(); ++i) printf("device %s\n", ggml_backend_dev_name(ggml_backend_dev_get(i))); stop("no card"); } printf("card %s %s\n", ggml_backend_dev_name(dev), ggml_backend_dev_description(dev)); if (!dry && !strstr(ggml_backend_dev_name(dev), "ROCm")) stop("not ROCm");
    llama_model_params mp = llama_model_default_params(); mp.n_gpu_layers = 999; llama_model * m = llama_model_load_from_file(argv[1], mp); if (!m) stop("no model"); const int nv = llama_vocab_n_tokens(llama_model_get_vocab(m));
    llama_context_params cp = llama_context_default_params(); cp.n_ctx = BIG + 8192; cp.n_batch = 512; cp.n_ubatch = 512; cp.n_seq_max = 2; cp.kv_unified = true; cp.type_k = cp.type_v = GGML_TYPE_Q8_0; cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    llama_context * c = llama_init_from_model(m, cp); if (!c) stop("no context"); llama_context_params wp = cp; wp.n_ctx = 4096; wp.n_seq_max = 1; llama_context * w = llama_init_from_model(m, wp); if (!w) stop("no second context"); llama_memory_t mem = llama_get_memory(c);
    std::atomic<bool> end{false}; std::atomic<long> written{0}, bad_w{0};
    std::thread wt([&] { int pos = 0; uint32_t s = 7; while (!end) { if (pos > 3000) { llama_memory_clear(llama_get_memory(w), true); pos = 0; } if (!add(w, 0, 1, s++, nv)) { bad_w++; return; } llama_synchronize(w); pos++; written++; } });
    // sizes: one state just above 8 MiB, one just above a multiple of 8 MiB, others as they come
    const size_t M8 = 8u << 20; std::vector<int> lens; size_t best_over = SIZE_MAX, best_mod = SIZE_MAX; int l8 = 0, lm = 0, have = 0;
    for (int l = 64; l <= 2048 && l <= BIG; l += 1) { if (!add(c, 0, l - have, 1000 + l, nv)) stop("prompt"); have = l; const size_t s = llama_state_seq_get_size_ext(c, 0, 0); if (s > M8 && s - M8 < best_over) { best_over = s - M8; l8 = l; } if (s > 2*M8 && s % M8 != 0 && s % M8 < best_mod) { best_mod = s % M8; lm = l; } if (l8 && l > l8 + 200 && lm) break; if (l == 64 && s > M8 && l8 == l) { /* a hybrid model starts above it */ } }
    if (l8) lens.push_back(l8); if (lm && lm != l8) lens.push_back(lm); lens.push_back(BIG/7 + 3); lens.push_back(BIG);
    const size_t cap = [&] { llama_memory_seq_rm(mem, 0, -1, -1); have = 0; if (!add(c, 0, BIG, 42, nv)) stop("long prompt"); return llama_state_seq_get_size_ext(c, 0, 0) + 4096; }();
    ggml_backend_buffer_t pin = ggml_backend_buft_alloc_buffer(dry ? ggml_backend_dev_buffer_type(dev) : ggml_backend_dev_host_buffer_type(dev), cap); if (!pin) stop("no pinned memory"); uint8_t * P = (uint8_t *) ggml_backend_buffer_get_base(pin);
    long saves = 0, loads = 0, bytes = 0, bad = 0, busy = 0; const auto t0 = std::chrono::steady_clock::now();
    for (size_t li = 0; li < lens.size(); ++li) {
        llama_synchronize(c); llama_memory_clear(mem, true); if (!add(c, 0, lens[li], 77 + li, nv)) stop("prompt"); llama_synchronize(c);
        const size_t n = llama_state_seq_get_size_ext(c, 0, 0); if (llama_state_seq_get_data_ext(c, P, n, 0, 0) != n) stop("direct save"); std::vector<uint8_t> R(P, P + n); { const auto q0 = std::chrono::steady_clock::now(); size_t z = 0; for (int q = 0; q < 200; ++q) z += llama_state_seq_get_size_ext(c, 0, 0); printf("SIZE QUERY %d tokens: %.4f ms each (%zu)\n", lens[li], std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - q0).count()/200, z); } const int e0 = engaged; const long w0 = written; long b0 = bad; int nb = 0;
        for (int i = 0; i < N; ++i) {
            std::vector<uint8_t> S(n + 64); uint8_t * s = S.data() + (i*13) % 61; // new ordinary memory every time
            const auto under_way = [&] { if (++nb > 1500) { llama_memory_seq_rm(mem, 1, -1, -1); nb = 1; } if (!add(c, 1, 1 + i % 3, 9000 + i, nv)) stop("the third chat"); busy++; };
            under_way(); if (llama_state_seq_get_data_ext(c, s, n, 0, 0) != n) stop("save"); saves++; if (differ(s, R.data(), n)) { bad++; printf("SAVE %d of %d, %zu bytes\n", i, N, n); }
            llama_memory_seq_rm(mem, 0, -1, -1); under_way(); if (llama_state_seq_set_data_ext(c, s, n, 0, 0) != n) stop("load"); loads++; under_way();
            memset(P, 0xA5, n); { llama_synchronize(c); const int e1 = engaged; if (llama_state_seq_get_data_ext(c, P, n, 0, 0) != n) stop("direct copy"); ref_staged += engaged - e1; } if (differ(P, R.data(), n)) { bad++; printf("LOAD %d of %d, %zu bytes\n", i, N, n); } bytes += 2*(long) n;
        }
        printf("LEN %d tokens, state %zu bytes = %zu x 8 MiB + %zu | %d saves, %d loads | different %ld | the second chat wrote %ld tokens meanwhile | buffer seen %d\n", lens[li], n, n/M8, n % M8, N, N, bad - b0, written - w0, (int) engaged); (void) e0; fflush(stdout);
        if (li == 0) { std::vector<uint8_t> S = R; S[n - 5] ^= 1; llama_memory_seq_rm(mem, 0, -1, -1); const size_t r = llama_state_seq_set_data_ext(c, S.data(), n, 0, 0); if (llama_state_seq_get_data_ext(c, P, n, 0, 0) != n) stop("control"); printf("CONTROL one wrong bit is found: %s (%zu)\n", differ(P, R.data(), n) > 0 ? "yes" : "NO", r); }
    }
    end = true; wt.join(); const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    printf("RESULT %s saves %ld loads %ld different %ld, %.1f GiB compared, %.0f s, second chat %ld tokens (failed %ld), third chat busy before %ld copies, buffer engaged %d: %d to the host, %d to the card; reference copies through the buffer %ld\n", argv[1], saves, loads, bad, bytes/1073741824.0, sec, (long) written, (long) bad_w, busy, (int) engaged, (int) to_host, (int) to_card, ref_staged); fflush(stdout);
    const bool used = to_host >= saves && to_card >= loads && ref_staged == 0; if (!dry && !used) puts("NOT ENGAGED: not every save and load went through the buffer, or the reference did");
    _Exit(bad || bad_w || !written ? 1 : !dry && !used ? 5 : 0);
}
