// SPDX-License-Identifier: AGPL-3.0-only
// cmpops VOCABMODEL MMPROJ IMAGE... : every step of the picture encoder on the graphics card against the processor (public C API).
// After a step was compared, its result on the card is replaced by that of the processor (CHAIN=1: not), so each step starts from exact inputs.
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "mtmd.h"
#include "mtmd-helper.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>
struct step { std::string name, op, src; std::vector<uint8_t> data; ggml_type type; };
static std::vector<step> R; static size_t at; static bool ref, chain; struct worst { double e = 0; std::string name; double sum = 0; int n = 0; }; static std::map<std::string, worst> W; static int shown;
static bool readable(ggml_type t) { return t == GGML_TYPE_F32 || t == GGML_TYPE_F16 || t == GGML_TYPE_BF16; }
static float val(const uint8_t * p, ggml_type t, size_t i) { return t == GGML_TYPE_F32 ? ((const float *) p)[i] : t == GGML_TYPE_F16 ? ggml_fp16_to_fp32(((const ggml_fp16_t *) p)[i]) : ggml_bf16_to_fp32(((const ggml_bf16_t *) p)[i]); }
static bool view_op(const ggml_tensor * t) { return t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE || t->op == GGML_OP_NONE; }
static bool cb(ggml_tensor * t, bool ask, void *) {
    if (ask) return true;
    if (view_op(t) || !readable(t->type) || ggml_is_empty(t) || !ggml_is_contiguous(t)) return true;
    size_t nb = ggml_nbytes(t); std::vector<uint8_t> b(nb); ggml_backend_tensor_get(t, b.data(), 0, nb);
    if (ref) { std::string s; for (int i = 0; i < 5 && t->src[i]; i++) { char x[160]; snprintf(x, sizeof x, " | %s %s [%lld %lld %lld]", t->src[i]->name, ggml_type_name(t->src[i]->type), (long long) t->src[i]->ne[0], (long long) t->src[i]->ne[1], (long long) t->src[i]->ne[2]); s += x; } R.push_back({ t->name, ggml_op_desc(t), s, std::move(b), t->type }); return true; }
    size_t k = at; while (k < R.size() && k < at + 40 && (R[k].name != t->name || R[k].op != ggml_op_desc(t) || R[k].data.size() != nb)) k++;
    if (k >= R.size() || k >= at + 40) { if (shown++ < 12) printf("NOREF %s %s\n", ggml_op_desc(t), t->name); return true; }
    at = k + 1; const size_t n = nb / ggml_type_size(t->type); double d = 0, r = 0; for (size_t i = 0; i < n; i++) { double y = val(R[k].data.data(), t->type, i), x = val(b.data(), t->type, i) - y; d += x * x; r += y * y; }
    const double e = std::sqrt(d / (r + 1e-300)); auto & w = W[R[k].op]; w.sum += e; w.n++; if (!(e <= w.e)) { w.e = e; w.name = R[k].name; }
    if (e > 1e-2 && shown < 60) { shown++; printf("STEP %4zu %-14s %-28s [%lld %lld %lld] off by %.3e%s\n", k, R[k].op.c_str(), t->name, (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2], e, R[k].src.c_str()); }
    if (!chain) ggml_backend_tensor_set(t, R[k].data.data(), 0, nb);
    return true;
}
int main(int argc, char ** argv) {
    chain = getenv("CHAIN") != nullptr; ggml_backend_load_all(); llama_backend_init(); auto mp = llama_model_default_params(); mp.vocab_only = true; llama_model * model = llama_model_load_from_file(argv[1], mp); if (!model) return 3;
    mtmd_context * mc[2]; for (int g = 0; g < 2; g++) { auto vp = mtmd_context_params_default(); vp.use_gpu = g; vp.warmup = false; vp.n_threads = 8; vp.print_timings = false; vp.cb_eval = cb; if (getenv("NOFA")) vp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED; mc[g] = mtmd_init_from_file(argv[2], model, vp); if (!mc[g]) return 4; }
    for (int a = 3; a < argc; a++) {
        R.clear(); W.clear(); shown = 0; std::vector<float> out[2];
        for (int g = 0; g < 2; g++) {
            ref = !g; at = 0; auto w = mtmd_helper_bitmap_init_from_file(mc[g], argv[a], false, mtmd_helper_init_opt_default()); if (!w.bitmap) return 5;
            std::string text = mtmd_get_marker(mc[g]); mtmd_input_text it = {}; it.text = text.c_str(); it.text_len = text.size(); it.parse_special = true; auto * ch = mtmd_input_chunks_init(); const mtmd_bitmap * bm = w.bitmap; if (mtmd_tokenize(mc[g], ch, &it, &bm, 1)) return 7;
            for (size_t i = 0; i < mtmd_input_chunks_size(ch); i++) { auto * c = mtmd_input_chunks_get(ch, i); if (mtmd_input_chunk_get_type(c) == MTMD_INPUT_CHUNK_TYPE_TEXT) continue; size_t n = mtmd_input_chunk_get_n_tokens(c); if (mtmd_encode_chunk(mc[g], c)) return 8; const float * e = mtmd_get_output_embd(mc[g]); out[g].assign(e, e + n * 1024); break; }
            mtmd_input_chunks_free(ch); mtmd_bitmap_free(w.bitmap);
        }
        printf("== %s %s: %zu steps on the processor, matched up to %zu\n", argv[a], chain ? "errors add up" : "each step from exact inputs", R.size(), at);
        std::vector<std::pair<double, std::string>> v; for (auto & x : W) v.push_back({ x.second.e, x.first }); std::sort(v.rbegin(), v.rend()); for (auto & x : v) { auto & w = W[x.second]; printf("KIND %-16s %3d steps, mean %.2e, worst %.2e (%s)\n", x.second.c_str(), w.n, w.sum / w.n, w.e, w.name.c_str()); }
        fflush(stdout);
    }
    std::_Exit(0);
}
