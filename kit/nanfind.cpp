// SPDX-License-Identifier: AGPL-3.0-only
// nanfind MODEL MMPROJ IMAGE N_TEXT MODE : one picture request step by step through the public C API; which tensor holds the first NaN or +inf
// MODE all: every tensor is read (no fused operations); none: only the encoder's output and the logits
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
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

int main(int argc, char ** argv) {
    if (argc < 6) return 2;
    const bool all = !strcmp(argv[5], "all"); const int n_text = atoi(argv[4]);
    ggml_backend_load_all(); llama_backend_init();
    auto mp = llama_model_default_params(); mp.n_gpu_layers = getenv("NGL") ? atoi(getenv("NGL")) : -1; mp.load_mode = LLAMA_LOAD_MODE_NONE;
    llama_model * model = llama_model_load_from_file(argv[1], mp); if (!model) return 3;
    auto vp = mtmd_context_params_default(); vp.use_gpu = !getenv("VIT_CPU"); vp.warmup = false; vp.n_threads = 16; vp.print_timings = false; if (all) vp.cb_eval = cb;
    mtmd_context * mc = mtmd_init_from_file(argv[2], model, vp); if (!mc) return 4;
    auto cp = llama_context_default_params(); cp.n_ctx = 16384; cp.n_batch = 2048; cp.n_ubatch = 512; cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED; cp.n_threads = cp.n_threads_batch = 16; if (all) cp.cb_eval = cb;
    llama_context * lc = llama_init_from_model(model, cp); if (!lc) return 5;
    auto w = mtmd_helper_bitmap_init_from_file(mc, argv[3], false, mtmd_helper_init_opt_default()); if (!w.bitmap) return 6;
    std::string text; for (int i = 0; (int) text.size() < n_text * 5; i++) text += "The committee discussed water, rail and power projects in detail, and each member named one risk of project number " + std::to_string(i) + ". ";
    text = "[INST]" + text + mtmd_get_marker(mc) + "What is in this picture?[/INST]";
    mtmd_input_text it = {}; it.text = text.c_str(); it.text_len = text.size(); it.add_special = true; it.parse_special = true;
    auto * chunks = mtmd_input_chunks_init(); const mtmd_bitmap * bm = w.bitmap; if (mtmd_tokenize(mc, chunks, &it, &bm, 1)) return 7;
    const int n_embd = llama_model_n_embd_inp(model), n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model)); llama_pos past = 0; bool bad = false;
    for (size_t i = 0; i < mtmd_input_chunks_size(chunks); i++) {
        auto * c = mtmd_input_chunks_get(chunks, i); size_t n = mtmd_input_chunk_get_n_tokens(c); int r;
        if (mtmd_input_chunk_get_type(c) == MTMD_INPUT_CHUNK_TYPE_TEXT) {
            F.part = i ? "text-after" : "text-before"; r = mtmd_helper_eval_chunk_single(mc, lc, c, past, 0, 2048, true, &past);
        } else {
            F.part = "encoder"; r = mtmd_encode_chunk(mc, c); part_end(); float * e = mtmd_get_output_embd(mc); stat_t s = scan(e, GGML_TYPE_F32, n * n_embd); double sum = 0; for (size_t k = 0; k < n * n_embd; k++) sum += e[k] * e[k];
            printf("EMBD %zu tokens x %d: nan %zu +inf %zu -inf %zu, largest %.4g, rms %.4g\n", n, n_embd, s.nan, s.pinf, s.ninf, s.amax, std::sqrt(sum / (n * n_embd))); bad |= s.nan || s.pinf || s.ninf;
            F.part = "picture"; std::vector<float> copy(e, e + n * n_embd); if (!r) r = mtmd_helper_decode_image_chunk(mc, lc, c, copy.data(), past, 0, 2048, &past, nullptr, nullptr);
        }
        part_end(); printf("CHUNK %zu %s %zu tokens rc %d past %d\n", i, F.part, n, r, (int) past); fflush(stdout); if (r) return 8;
        if (mtmd_input_chunk_get_type(c) == MTMD_INPUT_CHUNK_TYPE_TEXT) { float * l = llama_get_logits_ith(lc, -1); stat_t s = scan(l, GGML_TYPE_F32, n_vocab); printf("LOGITS after chunk %zu: nan %zu inf %zu, largest %.4g\n", i, s.nan, s.pinf + s.ninf, s.amax); bad |= s.nan || s.pinf; }
    }
    printf("VERDICT nanfind %s\n", bad ? "NOT FINITE" : "finite"); fflush(stdout); std::_Exit(0);
}
