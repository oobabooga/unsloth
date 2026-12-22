// repool_probe: prefill or load a sequence of N cells, then run one step that re-pools the QSA index
// repool_probe MODEL DEV(cpu|Vulkan0) KVTYPE(f16|q8_0) UB MODE N OUT
//   MODE save    : prefill N random tokens, write the sequence state to OUT.state and the logits of the next token to OUT.fresh
//   MODE restore : load OUT.state (the RAM prompt cache path: a full seq state set), decode the next token, logits to OUT.restore.DEV
//   MODE ckpt    : load + decode is replaced by a partial checkpoint get / set and seq_rm after the fresh prefill
//   MODE cp      : fresh prefill, seq_cp 0 -> 1, decode the next token on sequence 1
//   MODE wg      : prefill N, checkpoint, restore, seq_cp, seq_add (if allowed) with a step after each: for the group-count log
#include "llama.h"
#include "ggml-backend.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <chrono>
#include <string>
#include <vector>
#include <fstream>
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static llama_token tok(int64_t i, int n_vocab) { uint64_t x = (uint64_t) i*0x9E3779B97F4A7C15ull + 12345; x ^= x >> 29; x *= 0xBF58476D1CE4E5B9ull; x ^= x >> 32; return (llama_token) (x % (uint64_t) n_vocab); }
static bool step(llama_context * c, int nv, int64_t p0, int64_t n, llama_seq_id s, bool out) {
    const int64_t nb = llama_n_batch(c);
    llama_batch b = llama_batch_init(nb, 0, 1);
    const double t0 = now(); double tl = t0;
    for (int64_t i = 0; i < n; i += nb) {
        b.n_tokens = (int32_t) std::min(nb, n - i);
        for (int j = 0; j < b.n_tokens; ++j) {
            b.token[j] = tok(p0 + i + j, nv); b.pos[j] = p0 + i + j; b.n_seq_id[j] = 1; b.seq_id[j][0] = s;
            b.logits[j] = out && i + j == n - 1;
        }
        const int rc = llama_decode(c, b);
        if (rc != 0) { fprintf(stderr, "decode rc %d at %lld\n", rc, (long long) (p0 + i)); llama_batch_free(b); return false; }
        if (now() - tl > 60) { tl = now(); printf("  at %lld, %.0f tok/s\n", (long long) (p0 + i), (i + nb)/(tl - t0)); fflush(stdout); }
    }
    llama_synchronize(c);
    llama_batch_free(b);
    return true;
}
static void dump(llama_context * c, int nv, const std::string & f) {
    const float * l = llama_get_logits_ith(c, -1);
    std::ofstream(f, std::ios::binary).write((const char *) l, nv*sizeof(float));
    double h = 0; for (int i = 0; i < nv; ++i) h += l[i]*l[i];
    printf("logits %s norm %.6f first %.6f %.6f\n", f.c_str(), std::sqrt(h), l[0], l[1]); fflush(stdout);
}
int main(int argc, char ** argv) {
    if (argc < 8) return 2;
    const std::string dev = argv[2], kv = argv[3], mode = argv[5], out = argv[7];
    const int64_t N = atoll(argv[6]);
    if (const char * p = getenv("PROBE_BACKENDS")) ggml_backend_load_all_from_path(p); else ggml_backend_load_all();
    llama_log_set([](ggml_log_level l, const char * t, void *) { if (l >= GGML_LOG_LEVEL_WARN && l != GGML_LOG_LEVEL_CONT) fputs(t, stderr); }, nullptr);
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    ggml_backend_dev_t devs[2] = { nullptr, nullptr };
    if (dev == "cpu") { mp.n_gpu_layers = 0; devs[0] = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU); }
    else { devs[0] = ggml_backend_dev_by_name(dev.c_str()); mp.n_gpu_layers = 999; if (!devs[0]) { printf("NO DEVICE %s\n", dev.c_str()); return 3; } }
    if (dev != "cpu") mp.devices = devs;
    llama_model * m = llama_model_load_from_file(argv[1], mp);
    if (!m) return 4;
    llama_context_params cp = llama_context_default_params();
    const char * ectx = getenv("PROBE_CTX");
    cp.n_ctx = ectx ? atoi(ectx) : 530432; cp.n_seq_max = getenv("PROBE_SEQ") ? atoi(getenv("PROBE_SEQ")) : 4; cp.kv_unified = true; cp.n_batch = 2048; cp.n_ubatch = atoi(argv[4]);
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.type_k = cp.type_v = kv == "q8_0" ? GGML_TYPE_Q8_0 : GGML_TYPE_F16;
    const char * nt = getenv("PROBE_T"); cp.n_threads = cp.n_threads_batch = nt ? atoi(nt) : 8;
    if (dev == "cpu") cp.offload_kqv = false;
    llama_context * c = llama_init_from_model(m, cp);
    if (!c) { printf("ctx failed\n"); return 5; }
    const int nv = llama_vocab_n_tokens(llama_model_get_vocab(m));
    llama_memory_t mem = llama_get_memory(c);
    printf("dev %s kv %s ub %d mode %s N %lld n_ctx %u\n", dev.c_str(), kv.c_str(), cp.n_ubatch, mode.c_str(), (long long) N, llama_n_ctx(c)); fflush(stdout);
    const double t0 = now();
    if (mode == "restore") {
        std::ifstream f(out + ".state", std::ios::binary); std::vector<uint8_t> st((std::istreambuf_iterator<char>(f)), {});
        const size_t r = llama_state_seq_set_data(c, st.data(), st.size(), 0);
        printf("restored %zu of %zu bytes, pos_max %d\n", r, st.size(), llama_memory_seq_pos_max(mem, 0)); fflush(stdout);
        if (r == 0) return 6;
        if (!step(c, nv, N, 1, 0, true)) return 7;
        dump(c, nv, out + ".restore." + dev);
        // a few more tokens on top of the re-pooled index
        if (!step(c, nv, N + 1, 700, 0, true)) return 7;
        dump(c, nv, out + ".restore700." + dev);
        printf("STEP OK %.1f s\n", now() - t0);
        return 0;
    }
    if (mode == "list") {
        // N is a comma list: at every length save the state, then decode one token (fresh logits); checkpoint and seq_cp at the end
        int64_t p = 0; int64_t last = 0;
        for (const char * q = argv[6]; q && *q; q = strchr(q, ',') ? strchr(q, ',') + 1 : nullptr) {
            const int64_t n = atoll(q); const std::string o = out + "." + std::to_string(n);
            if (!step(c, nv, p, n - p, 0, true)) return 7;
            std::vector<uint8_t> st(llama_state_seq_get_size(c, 0));
            const size_t r = llama_state_seq_get_data(c, st.data(), st.size(), 0);
            std::ofstream(o + ".state", std::ios::binary).write((const char *) st.data(), r);
            if (!step(c, nv, n, 1, 0, true)) return 7;
            printf("%lld cells, %.1f s\n", (long long) n, now() - t0);
            dump(c, nv, o + ".fresh." + dev);
            p = last = n + 1;
        }
        std::vector<uint8_t> st(llama_state_seq_get_size_ext(c, 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));
        llama_state_seq_get_data_ext(c, st.data(), st.size(), 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
        if (!step(c, nv, last, 9, 0, true)) return 7;
        const size_t r = llama_state_seq_set_data_ext(c, st.data(), st.size(), 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
        const bool ok = llama_memory_seq_rm(mem, 0, last, -1);
        printf("checkpoint restored %zu bytes, seq_rm [%lld, end) %d\n", r, (long long) last, ok); fflush(stdout);
        if (!step(c, nv, last, 1, 0, true)) return 7;
        printf("CKPT STEP OK\n"); fflush(stdout);
        llama_memory_seq_cp(mem, 0, 1, -1, -1);
        if (!step(c, nv, last + 1, 1, 1, true)) return 7;
        printf("CP STEP OK\nLIST OK %.1f s\n", now() - t0);
        return 0;
    }
    if (!step(c, nv, 0, N, 0, true)) return 7;
    printf("prefill OK %lld tokens %.1f s\n", (long long) N, now() - t0); fflush(stdout);
    if (mode == "save") {
        std::vector<uint8_t> st(llama_state_seq_get_size(c, 0));
        const size_t r = llama_state_seq_get_data(c, st.data(), st.size(), 0);
        std::ofstream(out + ".state", std::ios::binary).write((const char *) st.data(), r);
        if (!step(c, nv, N, 1, 0, true)) return 7;
        dump(c, nv, out + ".fresh." + dev);
        if (!step(c, nv, N + 1, 700, 0, true)) return 7;
        dump(c, nv, out + ".fresh700." + dev);
    }
    if (mode == "ckpt" || mode == "wg") {
        std::vector<uint8_t> st(llama_state_seq_get_size_ext(c, 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));
        llama_state_seq_get_data_ext(c, st.data(), st.size(), 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
        if (!step(c, nv, N, 9, 0, true)) return 7;
        const size_t r = st.empty() ? 0 : llama_state_seq_set_data_ext(c, st.data(), st.size(), 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
        const bool ok = llama_memory_seq_rm(mem, 0, N, -1);
        printf("checkpoint restored %zu bytes, seq_rm [%lld, end) %d\n", r, (long long) N, ok); fflush(stdout);
        if (ok && !step(c, nv, N, 1, 0, true)) return 7;
        dump(c, nv, out + ".ckpt." + dev);
        printf("CKPT STEP OK\n"); fflush(stdout);
    }
    if (mode == "wg") {
        std::vector<uint8_t> st(llama_state_seq_get_size(c, 0));
        const size_t r = llama_state_seq_get_data(c, st.data(), st.size(), 0);
        const llama_pos p = llama_memory_seq_pos_max(mem, 0) + 1;
        llama_memory_seq_rm(mem, 0, -1, -1);
        printf("full restore %zu of %zu\n", llama_state_seq_set_data(c, st.data(), r, 0), r);
        if (!step(c, nv, p, 1, 0, true)) return 7;
        printf("WG RESTORE OK\n"); fflush(stdout);
        if (llama_memory_can_shift(mem)) {
            const llama_pos q = llama_memory_seq_pos_max(mem, 0) + 1;
            if (llama_memory_seq_rm(mem, 0, 64, 128)) {
                llama_memory_seq_add(mem, 0, 128, -1, -64);
                if (!step(c, nv, q - 64, 1, 0, true)) return 7;
                printf("WG SHIFT OK\n"); fflush(stdout);
            }
        }
    }
    if (mode == "cp" || mode == "wg") {
        const llama_pos p = llama_memory_seq_pos_max(mem, 0) + 1;
        llama_memory_seq_cp(mem, 0, 1, -1, -1);
        if (!step(c, nv, p, 1, 1, true)) return 7;
        dump(c, nv, out + ".cp." + dev);
        printf("CP STEP OK\n"); fflush(stdout);
    }
    printf("ALL OK %.1f s\n", now() - t0);
    llama_free(c); llama_model_free(m);
    return 0;
}
