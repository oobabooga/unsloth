// SPDX-License-Identifier: AGPL-3.0-only
// nanfind MODEL MMPROJ IMAGE N_TEXT MODE : one picture request step by step through the public C API; which tensor holds the first NaN or +inf
// MODE all: every tensor is read (no fused operations); none: only the encoder's output and the logits
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "gguf.h"
#include "mtmd.h"
#include "mtmd-helper.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

struct stat_t { size_t n = 0, nan = 0, pinf = 0, ninf = 0; double amax = 0; };

static bool readable(ggml_type t) { return t == GGML_TYPE_F32 || t == GGML_TYPE_F16 || t == GGML_TYPE_BF16; }

static stat_t scan(const void * data, ggml_type type, size_t n) {
    stat_t s; s.n = n;
    for (size_t i = 0; i < n; i++) {
        float v = type == GGML_TYPE_F32 ? ((const float *) data)[i] : type == GGML_TYPE_F16 ? ggml_fp16_to_fp32(((const ggml_fp16_t *) data)[i]) : ggml_bf16_to_fp32(((const ggml_bf16_t *) data)[i]);
        if (std::isnan(v)) s.nan++; else if (std::isinf(v)) { if (v > 0) s.pinf++; else s.ninf++; } else if (std::fabs(v) > s.amax) s.amax = std::fabs(v);
    }
    return s;
}

struct finder { const char * part = ""; int shown = 0; size_t seen = 0; std::vector<uint8_t> buf; std::map<std::string, std::pair<double, std::string>> top; };
static finder F;

static stat_t stat_of(const ggml_tensor * t) {
    if (!t || !readable(t->type) || (!t->buffer && !(t->view_src && t->view_src->buffer))) return {};
    size_t nb = ggml_nbytes(t); F.buf.resize(nb); ggml_backend_tensor_get(t, F.buf.data(), 0, nb);
    return scan(F.buf.data(), t->type, nb / ggml_type_size(t->type));
}

static bool cb(ggml_tensor * t, bool ask, void *) {
    if (ask) return true;
    F.seen++;
    if (!readable(t->type) || ggml_is_empty(t)) return true;
    stat_t s = stat_of(t); const char * op = ggml_op_desc(t);
    auto & m = F.top[op]; if (s.amax > m.first) m = { s.amax, t->name };
    if ((s.nan || s.pinf) && F.shown < 14) {
        F.shown++;
        printf("HIT %s node %zu %s '%s' %s [%lld %lld %lld %lld]: nan %zu +inf %zu -inf %zu of %zu, largest finite %.4g\n", F.part, F.seen, op, t->name, ggml_type_name(t->type), (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2], (long long) t->ne[3], s.nan, s.pinf, s.ninf, s.n, s.amax);
        for (int i = 0; i < 4 && t->src[i]; i++) { stat_t q = stat_of(t->src[i]); printf("    src%d '%s' %s %s [%lld %lld %lld]: nan %zu +inf %zu, largest %.4g\n", i, t->src[i]->name, ggml_op_desc(t->src[i]), ggml_type_name(t->src[i]->type), (long long) t->src[i]->ne[0], (long long) t->src[i]->ne[1], (long long) t->src[i]->ne[2], q.nan, q.pinf, q.amax); }
        fflush(stdout);
    }
    return true;
}

static void part_end() {
    if (!F.top.empty()) { printf("LARGEST %s:", F.part); for (auto & x : F.top) if (x.second.first > 2000) printf(" %s %.4g (%s);", x.first.c_str(), x.second.first, x.second.second.c_str()); printf("\n"); }
    F.top.clear(); F.shown = 0; F.seen = 0; fflush(stdout);
}


#ifndef _WIN32
// ACC=F32|F16 : the products that ask for BF16 sums ask for this instead; the program's symbol comes before that of the library
#include <dlfcn.h>
static int n_acc = 0;
extern "C" bool ggml_prec_set_acc(struct ggml_tensor * a, enum ggml_prec prec) {
    static auto real = (bool (*)(struct ggml_tensor *, enum ggml_prec)) dlsym(RTLD_NEXT, "ggml_prec_set_acc"); static const char * e = getenv("ACC");
    if (e && prec == GGML_PREC_BF16) { prec = !strcmp(e, "F32") ? GGML_PREC_F32 : GGML_PREC_F16; n_acc++; }
    return real(a, prec);
}
#else
static int n_acc = 0;
#endif

int main(int argc, char ** argv) {   // enc VOCABMODEL MMPROJ IMAGE... : the encoder alone, the largest value of each layer's last product and of its input
    ggml_backend_load_all(); llama_backend_init(); auto mp = llama_model_default_params(); mp.vocab_only = true; llama_model * model = llama_model_load_from_file(argv[1], mp); if (!model) return 3; size_t nd = 0; { gguf_init_params gp = { true, nullptr }; gguf_context * g = gguf_init_from_file(argv[2], gp); int64_t k = g ? gguf_find_key(g, "clip.vision.projection_dim") : -1; if (k >= 0) nd = gguf_get_val_u32(g, k); printf("DIM %zu\n", nd); if (!nd) return 6; }
    auto vp = mtmd_context_params_default(); vp.use_gpu = !getenv("VIT_CPU"); vp.warmup = false; vp.n_threads = 8; vp.print_timings = false; if (getenv("NOFA")) vp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED; if (!getenv("NOCB")) vp.cb_eval = cb; mtmd_context * mc = mtmd_init_from_file(argv[2], model, vp); if (!mc) return 4;
    int rep = getenv("ENC_REP") ? atoi(getenv("ENC_REP")) : 1; for (int k = 0; k < rep; k++) for (int a = 3; a < argc; a++) {
        auto w = mtmd_helper_bitmap_init_from_file(mc, argv[a], false, mtmd_helper_init_opt_default()); if (!w.bitmap) { printf("no %s\n", argv[a]); continue; }
        std::string text = mtmd_get_marker(mc); mtmd_input_text it = {}; it.text = text.c_str(); it.text_len = text.size(); it.parse_special = true; auto * chunks = mtmd_input_chunks_init(); const mtmd_bitmap * bm = w.bitmap; if (mtmd_tokenize(mc, chunks, &it, &bm, 1)) return 7;
        for (size_t i = 0; i < mtmd_input_chunks_size(chunks); i++) { auto * c = mtmd_input_chunks_get(chunks, i); if (mtmd_input_chunk_get_type(c) == MTMD_INPUT_CHUNK_TYPE_TEXT) continue;
            size_t n = mtmd_input_chunk_get_n_tokens(c); F.part = "encoder"; F.top.clear(); F.shown = 0; int64_t t0 = ggml_time_us(); int r = mtmd_encode_chunk(mc, c); double ms = (ggml_time_us() - t0) / 1e3; stat_t s = scan(mtmd_get_output_embd(mc), GGML_TYPE_F32, n * nd);
            const float * e = mtmd_get_output_embd(mc); const char * bn = argv[a]; for (const char * z = argv[a]; *z; z++) if (*z == '/' || *z == 92) bn = z + 1;
            if (const char * d = getenv("ENC_DUMP")) { if (FILE * f = fopen((std::string(d) + "/" + bn + ".bin").c_str(), "wb")) { fwrite(e, 4, n * nd, f); fclose(f); } }
            if (const char * d = getenv("ENC_REF")) { std::vector<float> q(n * nd); FILE * f = fopen((std::string(d) + "/" + bn + ".bin").c_str(), "rb"); if (f && fread(q.data(), 4, q.size(), f) == q.size()) { double mn = 1, sum = 0, d2 = 0, r2 = 0; size_t bad = 0;
                for (size_t t = 0; t < n; t++) { double x = 0, y = 0, z = 0; for (size_t k = 0; k < nd; k++) { double u = e[t * nd + k], v = q[t * nd + k]; x += u * v; y += u * u; z += v * v; d2 += (u - v) * (u - v); r2 += v * v; } double c = x / std::sqrt(y * z); if (!(c == c)) { bad++; d2 = 0; r2 = 0; continue; } sum += c; if (c < mn) mn = c; }
                printf("REF %s tokens without a number %zu of %zu | cosine to the processor: lowest %.6f mean %.6f | relative difference %.3e\n", bn, bad, n, mn, sum / (n - bad), std::sqrt(d2 / r2)); } else printf("REF %s none\n", bn); if (f) fclose(f); }
            printf("ENC %s tokens %zu rc %d %.0f ms | embeddings: nan %zu inf %zu largest %.4g |", strrchr(argv[a], '/') ? strrchr(argv[a], '/') + 1 : argv[a], n, r, ms, s.nan, s.pinf + s.ninf, s.amax); for (auto & x : F.top) if (x.second.first > 10000) printf(" %s %.0f (%s);", x.first.c_str(), x.second.first, x.second.second.c_str()); printf("\n"); fflush(stdout); }
        mtmd_input_chunks_free(chunks); mtmd_bitmap_free(w.bitmap); }
    printf("ACC %s: %d requests changed\n", getenv("ACC") ? getenv("ACC") : "as shipped", n_acc); fflush(stdout);
    std::_Exit(0);
}
