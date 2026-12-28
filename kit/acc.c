// SPDX-License-Identifier: AGPL-3.0-only
// LD_PRELOAD=./acc.so ACC=F32|F16 : products that ask for BF16 sums ask for this instead (public API of ggml, test only)
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "ggml.h"
static int n = 0;
bool ggml_prec_set_acc(struct ggml_tensor * a, enum ggml_prec prec) {
    static bool (*real)(struct ggml_tensor *, enum ggml_prec) = 0; const char * e = getenv("ACC");
    if (!real) real = (bool (*)(struct ggml_tensor *, enum ggml_prec)) dlsym(RTLD_NEXT, "ggml_prec_set_acc");
    if (e && prec == GGML_PREC_BF16) { prec = !strcmp(e, "F32") ? GGML_PREC_F32 : GGML_PREC_F16; if (n++ % 1000 == 0) { fprintf(stderr, "ACC %s: %d requests changed\n", e, n); fflush(stderr); } }
    return real(a, prec);
}
