// Accounts HIP memory as AMD's Windows runtime does (ROCm/rocm-systems clr: palresource.cpp, paldevice.cpp) on a card of WM_TOTAL MiB.
// Real allocations are untouched. "sys" = bytes that would not fit in video memory at the moment they were made.
#define _GNU_SOURCE
#include <dlfcn.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#define MIB (1024.0 * 1024.0)
#define N 65536
typedef struct { void *p; size_t size, need; int sys, vmm; } A;
static A live[N]; static size_t cache[4096]; static int nc;           // cache[0] = newest
static double total = 16304, visible = 16175, room = 15774, keep = 1024;
static size_t vram, sysm, cached; static FILE *out; static double lowest = 1e9;
static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
static double envf(const char *k, double d) { const char *s = getenv(k); return s && *s ? atof(s) : d; }
static double now(void) { struct timespec t; clock_gettime(CLOCK_REALTIME, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static void *real(const char *n) {
    static void *h; void *f = dlsym(RTLD_NEXT, n);
    if (f) return f;
    if (!h) h = dlopen("libamdhip64.so.7", RTLD_NOLOAD | RTLD_LAZY);
    f = h ? dlsym(h, n) : NULL;
    if (!f) { fprintf(stderr, "winmem: %s not found\n", n); abort(); }
    return f;
}
static void init(void) {
    if (out) return;
    total = envf("WM_TOTAL", total); visible = envf("WM_VISIBLE", visible);
    room = total - envf("WM_HELD", 0) - envf("WM_UNSEEN", 530); keep = envf("GPU_MAX_RESOURCE_CACHE_SIZE", total / 8);
    const char *p = getenv("WM_LOG"); out = p ? fopen(p, "a") : stderr; setvbuf(out, NULL, _IOLBF, 0);
    fprintf(out, "# total=%.0f visible=%.0f room=%.0f keep=%.0f\n", total, visible, room, keep);
}
static void drop_last(void) { if (nc) cached -= cache[--nc]; }
static void note(const char *op, size_t size, int sys) {
    double left = room - (vram + cached) / MIB;
    if (left < lowest) lowest = left;
    if (size >= 1 << 20) fprintf(out, "%.3f %s %.1f sys=%d vram=%.1f kept=%.1f sysram=%.1f left=%.1f\n", now(), op, size / MIB, sys,
                                 vram / MIB, cached / MIB, sysm / MIB, left);
}
static void add(void *p, size_t size, int vmm) {
    pthread_mutex_lock(&mu); init();
    size_t real_size = size; int hit = 0;
    if (!vmm && size < keep * MIB)
        for (int i = 0; i < nc; i++) if (size <= cache[i] && size > cache[i] / 2) {
            real_size = cache[i]; cached -= cache[i]; memmove(cache + i, cache + i + 1, (--nc - i) * sizeof *cache); hit = 1; break;
        }
    int sys = !hit && (vram + cached + real_size) / MIB > room;
    if (sys) sysm += real_size; else vram += real_size;
    for (int i = 0; i < N; i++) if (!live[i].p) { live[i] = (A){p, real_size, size, sys, vmm}; break; }
    note(vmm ? "vmm" : hit ? "reuse" : "alloc", real_size, sys);
    pthread_mutex_unlock(&mu);
}
static void del(void *p) {
    pthread_mutex_lock(&mu); init();
    for (int i = 0; i < N; i++) if (live[i].p == p) {
        A a = live[i]; live[i].p = NULL;
        if (a.sys) sysm -= a.size; else vram -= a.size;
        // A kept buffer that sits in system RAM is dropped here, so the count of kept video memory stays exact.
        if (!a.vmm && !a.sys && a.size < keep * MIB && nc < 4096) {
            while ((cached + a.size) / MIB > keep) drop_last();
            memmove(cache + 1, cache, nc++ * sizeof *cache); cache[0] = a.size; cached += a.size;
        }
        note("free", a.size, a.sys); break;
    }
    pthread_mutex_unlock(&mu);
}
int hipMalloc(void **p, size_t s) { static int (*f)(void **, size_t); if (!f) f = real("hipMalloc"); int e = f(p, s); if (!e && *p) add(*p, s, 0); return e; }
int hipFree(void *p) { static int (*f)(void *); if (!f) f = real("hipFree"); if (p) del(p); return f(p); }
int hipMemCreate(void **h, size_t s, const void *prop, unsigned long long fl) {
    static int (*f)(void **, size_t, const void *, unsigned long long); if (!f) f = real("hipMemCreate");
    int e = f(h, s, prop, fl); if (!e) add(*h, s, 1); return e;
}
int hipMemRelease(void *h) { static int (*f)(void *); if (!f) f = real("hipMemRelease"); del(h); return f(h); }
int hipMemGetInfo(size_t *fr, size_t *to) {
    static int (*f)(size_t *, size_t *); if (!f) f = real("hipMemGetInfo");
    int e = f(fr, to); pthread_mutex_lock(&mu); init();
    double left = visible - (vram + sysm) / MIB;
    *to = total * MIB; *fr = left > 0 ? (size_t)(left * MIB) : 0; pthread_mutex_unlock(&mu); return e;
}
int hipGetDevicePropertiesR0600(void *prop, int dev) {
    static int (*f)(void *, int); if (!f) f = real("hipGetDevicePropertiesR0600");
    int e = f(prop, dev); init();
    if (!e) { *(size_t *)((char *)prop + 288) = total * MIB; *(int *)((char *)prop + 396) = 0; }
    return e;
}
int hipDeviceGetAttribute(int *v, int attr, int dev) {
    static int (*f)(int *, int, int); if (!f) f = real("hipDeviceGetAttribute");
    int e = f(v, attr, dev); if (!e && attr == 16) *v = 0; return e;
}
