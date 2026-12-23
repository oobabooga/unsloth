// SPDX-License-Identifier: AGPL-3.0-only
// mem233 MODEL NGL UBATCH: work buffers of a model from its header alone (no weights are read)
#include "llama.h"
#include "../src/llama-ext.h"
#include "ggml-backend.h"
#include <cstdio>
#include <cstdlib>
int main(int argc, char ** argv) {
    if (argc < 4) return 2;
    llama_log_set([](ggml_log_level l, const char * s, void *) { if (l >= GGML_LOG_LEVEL_ERROR) fputs(s, stderr); }, nullptr);
    ggml_backend_load_all();
    auto mp = llama_model_default_params(); mp.no_alloc = true; mp.load_mode = LLAMA_LOAD_MODE_NONE; // as common/fit.cpp: no_alloc maps nothing
     mp.n_gpu_layers = atoi(argv[2]);
    llama_model * m = llama_model_load_from_file(argv[1], mp);
    if (!m) { printf("LOAD_FAIL\n"); return 3; }
    auto cp = llama_context_default_params(); cp.n_ctx = 32768; cp.n_batch = 2048; cp.n_ubatch = atoi(argv[3]); cp.n_seq_max = 1; cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    llama_context * c = llama_init_from_model(m, cp);
    if (!c) { printf("CTX_FAIL\n"); return 4; }
    for (const auto & [buft, d] : llama_get_memory_breakdown(c)) printf("MEM %s compute %zu context %zu\n", ggml_backend_buft_name(buft), d.compute, d.context);
    return 0;
}
