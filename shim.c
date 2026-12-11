// Emulates the 6900 XT: hipHostRegister refuses file-backed (memory-mapped GGUF) ranges and
// registers anonymous ones normally.
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>

typedef int hipError_t;
typedef hipError_t (*reg_fn)(void *, size_t, unsigned int);

static int file_backed(const void *p) {
    FILE *f = fopen("/proc/self/maps", "r");
    if (!f) return 0;
    char line[4096];
    uintptr_t a = (uintptr_t)p;
    int res = 0;
    while (fgets(line, sizeof line, f)) {
        unsigned long lo, hi, off, inode;
        char perms[8], dev[16];
        if (sscanf(line, "%lx-%lx %7s %lx %15s %lu", &lo, &hi, perms, &off, dev, &inode) < 6) continue;
        if (a >= lo && a < hi) { res = inode != 0; break; }
    }
    fclose(f);
    return res;
}

hipError_t hipHostRegister(void *p, size_t size, unsigned int flags) {
    static reg_fn real;
    if (!real) real = (reg_fn)dlvsym(RTLD_NEXT, "hipHostRegister", "hip_4.2");
    if (!real) real = (reg_fn)dlsym(RTLD_NEXT, "hipHostRegister");
    if (file_backed(p)) {
        fprintf(stderr, "dc091-shim: refusing hipHostRegister of a file mapping (%zu MiB)\n", size >> 20);
        return 1; // hipErrorInvalidValue
    }
    if (!real) {
        fprintf(stderr, "dc091-shim: real hipHostRegister not found\n");
        return 1;
    }
    hipError_t r = real(p, size, flags);
    fprintf(stderr, "dc091-shim: passed hipHostRegister of anonymous memory (%zu MiB) -> %d\n", size >> 20, r);
    return r;
}
