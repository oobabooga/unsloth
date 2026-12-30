// SPDX-License-Identifier: AGPL-3.0-only
// LD_PRELOAD tool of row 1045, works with any public llama.cpp package (ROCm, Vulkan, CPU):
//  POISON_MEM=0x..   a sequence removed from position 0 to the end: the K/V and state memory is filled with this byte (0x00 = really empty)
//  POISON_COMP=0x..  every graph allocation: the compute buffers are filled with this byte before the inputs are set
//  DUMP=PREFIX     requests DUMP_REQ (default 1,2,5) in full: PREFIX.<request> holds logits of the experts, layer outputs, result (read by layers.py; start the server with --no-warmup)
//  TRACE=FILE        one line per computed node: graph, op, name, type, shape, hash of its output, sum, sources
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <time.h>
#include "ggml.h"
#include "ggml-backend.h"
static int mem = -1, comp = -1, now = 0; static long n_mem, n_comp, n_buf, n_graph, n_node; static FILE * tr, * du; static const char * dump; static int req = 0, seen = 0; static double fill_ms = 0;
static double ms(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec*1e3 + t.tv_nsec/1e6; }
static int env(const char * k) { const char * v = getenv(k); return v && *v ? (int) strtol(v, NULL, 0) : -1; }
static void report(void) { fprintf(stderr, "POISON memory fills %ld (buffers %ld), graph allocations filled %ld, graphs %ld, nodes %ld, one memory fill %.1f ms\n", n_mem, n_buf, n_comp, n_graph, n_node, n_mem ? fill_ms/n_mem : 0.0); if (tr) fclose(tr); }
__attribute__((constructor)) static void init(void) { mem = env("POISON_MEM"); comp = env("POISON_COMP"); const char * t = getenv("TRACE"); if (t && *t) tr = fopen(t, "w"); dump = getenv("DUMP"); if (dump && !*dump) dump = NULL; atexit(report); }
#define REAL(name) static __typeof__(&name) real; if (!real) real = (__typeof__(&name)) dlsym(RTLD_NEXT, #name)
void ggml_backend_buffer_clear(ggml_backend_buffer_t b, uint8_t v) { REAL(ggml_backend_buffer_clear); if (now) { v = (uint8_t) mem; n_buf++; } real(b, v); }
void llama_memory_clear(void * m, bool data) { static void (*real)(void *, bool); if (!real) real = dlsym(RTLD_NEXT, "llama_memory_clear"); real(m, data); }
bool llama_memory_seq_rm(void * m, int32_t s, int32_t p0, int32_t p1) {
    static bool (*real)(void *, int32_t, int32_t, int32_t); if (!real) real = dlsym(RTLD_NEXT, "llama_memory_seq_rm");
    bool r = real(m, s, p0, p1);
    if (mem >= 0 && p0 <= 0 && p1 < 0) { double t = ms(); now = 1; llama_memory_clear(m, true); now = 0; n_mem++; fill_ms += ms() - t; }
    if (p0 <= 0 && p1 < 0 && (seen || !req)) { seen = 0; req++; if (du) fclose(du); du = NULL; }
    return r;
}
static uint8_t * tmp; static size_t cap;
static bool cb(struct ggml_tensor * t, bool ask, void * u) {
    (void) u; if (ask) return true;
    n_node++; const size_t n = ggml_nbytes(t); if (n > cap) { cap = n; tmp = realloc(tmp, cap); }
    if (n) ggml_backend_tensor_get(t, tmp, 0, n);
    uint64_t h = 1469598103934665603ull; for (size_t i = 0; i + 8 <= n; i += 8) { uint64_t w; memcpy(&w, tmp + i, 8); h = (h ^ w) * 1099511628211ull; h ^= h >> 29; } for (size_t i = n & ~(size_t) 7; i < n; i++) h = (h ^ tmp[i]) * 1099511628211ull;
    double s = 0; if (t->type == GGML_TYPE_F32) { const float * f = (const float *) tmp; for (size_t i = 0; i < n/4; i++) s += f[i]; }
    fprintf(tr, "%ld|%s|%s|%s|%lld,%lld,%lld,%lld|%016llx|%.9g|%s|%s|%s\n", n_graph, ggml_op_desc(t), t->name, ggml_type_name(t->type), (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2], (long long) t->ne[3], (unsigned long long) h, s,
        t->src[0] ? t->src[0]->name : "", t->src[1] ? t->src[1]->name : "", t->src[2] ? t->src[2]->name : "");
    return true;
}
static bool want(void) { const char * l = getenv("DUMP_REQ"); if (!l) l = "1,2,5"; char k[16]; snprintf(k, sizeof k, "%d", req); size_t n = strlen(k); for (const char * p = l; p; p = strchr(p, ','), p = p ? p + 1 : p) if (!strncmp(p, k, n) && (p[n] == ',' || !p[n])) return true; return false; }
static bool cbd(struct ggml_tensor * t, bool ask, void * u) {
    (void) u; const bool hit = t->type == GGML_TYPE_F32 && t->view_src == NULL && (!strncmp(t->name, "ffn_moe_logits-", 15) || !strncmp(t->name, "l_last-", 7) || !strncmp(t->name, "l_out-", 6) || !strcmp(t->name, "result_output"));
    if (ask) return hit && want();
    if (!hit || !want() || ggml_nelements(t) == 0) return true;
    if (!du) { char f[4096]; snprintf(f, sizeof f, "%s.%d", dump, req); du = fopen(f, "wb"); }
    seen = 1; const size_t n = ggml_nbytes(t); if (n > cap) { cap = n; tmp = realloc(tmp, cap); }
    ggml_backend_tensor_get(t, tmp, 0, n); const int64_t rows = t->ne[t->ne[2] > 1 ? 2 : 1]; int64_t h[2] = { ggml_nelements(t)/rows, rows };
    fwrite(t->name, 1, 64, du); fwrite(h, 8, 2, du); fwrite(tmp, 1, n, du); return true;
}
bool ggml_backend_sched_alloc_graph(ggml_backend_sched_t sched, struct ggml_cgraph * g) {
    REAL(ggml_backend_sched_alloc_graph); if (!real(sched, g)) return false;
    if (tr) { ggml_backend_sched_set_eval_callback(sched, cb, NULL); } else if (dump) { seen |= !want(); ggml_backend_sched_set_eval_callback(sched, cbd, NULL); }
    if (comp >= 0) {
        ggml_backend_sched_synchronize(sched); ggml_backend_buffer_t done[64]; int nd = 0;
        for (int i = 0; i < ggml_graph_n_nodes(g); i++) {
            struct ggml_tensor * t = ggml_graph_node(g, i);
            for (int k = -1; k < GGML_MAX_SRC; k++) {
                struct ggml_tensor * x = k < 0 ? t : t->src[k]; if (!x) continue; if (x->view_src) x = x->view_src;
                ggml_backend_buffer_t b = x->buffer; if (!b || ggml_backend_buffer_get_usage(b) != GGML_BACKEND_BUFFER_USAGE_COMPUTE) continue;
                int j = 0; while (j < nd && done[j] != b) j++; if (j < nd || nd == 64) continue;
                done[nd++] = b; ggml_backend_buffer_clear(b, (uint8_t) comp);
            }
        }
        if (nd) n_comp++;
    }
    return true;
}
enum ggml_status ggml_backend_sched_graph_compute_async(ggml_backend_sched_t sched, struct ggml_cgraph * g) { REAL(ggml_backend_sched_graph_compute_async); n_graph++; return real(sched, g); }
