// SPDX-License-Identifier: AGPL-3.0-only
// row288 hipshim: LD_PRELOAD interposer for the HIP runtime calls libggml-hip.so makes.
// Per API: call count, wall ns (CLOCK_MONOTONIC) and, for the non-hot calls, the calling thread's CPU ns
// (CLOCK_THREAD_CPUTIME_ID), split main thread (first thread that calls hipGraphLaunch / hipLaunchKernel) vs other threads.
// Stats are dumped on request: a client creates /dev/shm/hipshim_req_<pid>; a sleeping helper thread ("hipshim") polls for it
// every 20 ms, writes /dev/shm/hipshim_<pid>.txt (cumulative counters) and removes the request file.
// Levers (env, read once):
//   HIPSHIM_SYNC_SLEEP_US=N  hipStreamSynchronize / hipEventSynchronize first poll hipStreamQuery / hipEventQuery with an
//                            N us nanosleep between polls, then call the real sync (which returns at once on a finished stream).
//   HIPSHIM_DEVFLAGS=N       after the first hipSetDevice, call hipSetDeviceFlags(N) (1 = spin, 4 = blocking sync).
#define _GNU_SOURCE
#include <dlfcn.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

typedef int herr;
typedef struct { unsigned x, y, z; } dim3_t;

enum { F_STREAMSYNC, F_EVENTSYNC, F_DEVSYNC, F_GRAPHLAUNCH, F_LAUNCHKERNEL, F_MODLAUNCH, F_MEMCPYASYNC, F_MEMCPY,
       F_MEMCPY2DASYNC, F_MEMSETASYNC, F_EVENTRECORD, F_STREAMWAITEVENT, F_BEGINCAPTURE, F_ENDCAPTURE, F_GRAPHEXECUPDATE,
       F_GRAPHINSTANTIATE, F_GRAPHDESTROY, F_SETDEVICE, F_GETDEVICE, F_GETLASTERROR, F_SYNCPOLL, F_N };
static const char *NAMES[F_N] = {"hipStreamSynchronize", "hipEventSynchronize", "hipDeviceSynchronize", "hipGraphLaunch",
    "hipLaunchKernel", "hipModuleLaunchKernel", "hipMemcpyAsync", "hipMemcpy", "hipMemcpy2DAsync", "hipMemsetAsync",
    "hipEventRecord", "hipStreamWaitEvent", "hipStreamBeginCapture", "hipStreamEndCapture", "hipGraphExecUpdate",
    "hipGraphInstantiate", "hipGraphDestroy", "hipSetDevice", "hipGetDevice", "hipGetLastError", "sync_polls"};

// [thread class: 0 main, 1 other][func]
static _Atomic uint64_t C_n[2][F_N], C_wall[2][F_N], C_cpu[2][F_N];
static _Atomic long main_tid = 0;
static int sleep_us = -1, devflags = -1;
static void *real[F_N];
static herr (*real_query_stream)(void *);
static herr (*real_query_event)(void *);
static herr (*real_setdevflags)(unsigned);

static inline uint64_t now_ns(clockid_t c) { struct timespec t; clock_gettime(c, &t); return (uint64_t)t.tv_sec * 1000000000ull + t.tv_nsec; }
static inline long my_tid(void) { static __thread long t = 0; if (!t) t = syscall(SYS_gettid); return t; }
static inline int tclass(void) { long m = atomic_load_explicit(&main_tid, memory_order_relaxed); return (m && m == my_tid()) ? 0 : 1; }
static inline void claim_main(void) { long z = 0; atomic_compare_exchange_strong(&main_tid, &z, my_tid()); }
// libggml-hip.so is dlopen()ed (GGML_BACKEND_DL) with RTLD_LOCAL, so libamdhip64 is not in the global scope and RTLD_NEXT
// cannot see it: fall back to a handle on the already loaded libamdhip64.
static void *hiplib(void) {
    static void *h = NULL;
    if (!h) h = dlopen("libamdhip64.so.7", RTLD_NOW | RTLD_NOLOAD);
    if (!h) h = dlopen("libamdhip64.so", RTLD_NOW | RTLD_NOLOAD);
    if (!h) h = dlopen("libamdhip64.so.7", RTLD_NOW);
    if (!h) h = dlopen("libamdhip64.so", RTLD_NOW);
    return h;
}
static void *rsym(const char *n) { void *p = dlsym(RTLD_NEXT, n); if (!p && hiplib()) p = dlsym(hiplib(), n); return p; }
static void *sym(int i) { if (!real[i]) real[i] = rsym(NAMES[i]); return real[i]; }

#define REC(i, w0, c0, withcpu) do { int k_ = tclass(); atomic_fetch_add_explicit(&C_n[k_][i], 1, memory_order_relaxed); \
    atomic_fetch_add_explicit(&C_wall[k_][i], now_ns(CLOCK_MONOTONIC) - (w0), memory_order_relaxed); \
    if (withcpu) atomic_fetch_add_explicit(&C_cpu[k_][i], now_ns(CLOCK_THREAD_CPUTIME_ID) - (c0), memory_order_relaxed); } while (0)

static void dump(void) {
    char p[96], t[112]; snprintf(p, sizeof p, "/dev/shm/hipshim_%d.txt", getpid()); snprintf(t, sizeof t, "%s.tmp", p);
    FILE *f = fopen(t, "w"); if (!f) return;
    fprintf(f, "main_tid %ld sleep_us %d devflags %d\n", (long)atomic_load(&main_tid), sleep_us, devflags);
    for (int k = 0; k < 2; k++) for (int i = 0; i < F_N; i++) {
        uint64_t n = atomic_load(&C_n[k][i]); if (!n) continue;
        fprintf(f, "%s %s %llu %llu %llu\n", k ? "other" : "main", NAMES[i], (unsigned long long)n,
                (unsigned long long)atomic_load(&C_wall[k][i]), (unsigned long long)atomic_load(&C_cpu[k][i]));
    }
    fclose(f); rename(t, p);
}

static void *helper(void *a) {
    (void)a; char r[96]; snprintf(r, sizeof r, "/dev/shm/hipshim_req_%d", getpid());
    struct timespec ts = {0, 20 * 1000 * 1000};
    for (;;) { nanosleep(&ts, NULL); if (access(r, F_OK) == 0) { dump(); unlink(r); } }
    return NULL;
}

__attribute__((constructor)) static void init(void) {
    const char *e = getenv("HIPSHIM_SYNC_SLEEP_US"); sleep_us = e ? atoi(e) : -1;
    e = getenv("HIPSHIM_DEVFLAGS"); devflags = e ? atoi(e) : -1;
    pthread_t th; if (pthread_create(&th, NULL, helper, NULL) == 0) { pthread_setname_np(th, "hipshim"); pthread_detach(th); }
}

static void poll_wait(herr (*q)(void *), void *h) {
    if (sleep_us <= 0 || !q) return;
    struct timespec ts = {0, (long)sleep_us * 1000};
    uint64_t n = 0;
    while (q(h) == 600 /* hipErrorNotReady */) { nanosleep(&ts, NULL); n++; }
    atomic_fetch_add_explicit(&C_n[tclass()][F_SYNCPOLL], n, memory_order_relaxed);
}

herr hipStreamSynchronize(void *s) {
    uint64_t w = now_ns(CLOCK_MONOTONIC), c = now_ns(CLOCK_THREAD_CPUTIME_ID);
    if (sleep_us > 0) { if (!real_query_stream) real_query_stream = rsym("hipStreamQuery"); poll_wait(real_query_stream, s); }
    herr r = ((herr (*)(void *))sym(F_STREAMSYNC))(s); REC(F_STREAMSYNC, w, c, 1); return r;
}
herr hipEventSynchronize(void *e) {
    uint64_t w = now_ns(CLOCK_MONOTONIC), c = now_ns(CLOCK_THREAD_CPUTIME_ID);
    if (sleep_us > 0) { if (!real_query_event) real_query_event = rsym("hipEventQuery"); poll_wait(real_query_event, e); }
    herr r = ((herr (*)(void *))sym(F_EVENTSYNC))(e); REC(F_EVENTSYNC, w, c, 1); return r;
}
herr hipDeviceSynchronize(void) {
    uint64_t w = now_ns(CLOCK_MONOTONIC), c = now_ns(CLOCK_THREAD_CPUTIME_ID);
    herr r = ((herr (*)(void))sym(F_DEVSYNC))(); REC(F_DEVSYNC, w, c, 1); return r;
}
herr hipGraphLaunch(void *g, void *s) {
    claim_main(); uint64_t w = now_ns(CLOCK_MONOTONIC), c = now_ns(CLOCK_THREAD_CPUTIME_ID);
    herr r = ((herr (*)(void *, void *))sym(F_GRAPHLAUNCH))(g, s); REC(F_GRAPHLAUNCH, w, c, 1); return r;
}
herr hipLaunchKernel(const void *f, dim3_t g, dim3_t b, void **a, size_t shm, void *s) {
    claim_main(); uint64_t w = now_ns(CLOCK_MONOTONIC);
    herr r = ((herr (*)(const void *, dim3_t, dim3_t, void **, size_t, void *))sym(F_LAUNCHKERNEL))(f, g, b, a, shm, s);
    REC(F_LAUNCHKERNEL, w, 0, 0); return r;
}
herr hipModuleLaunchKernel(void *f, unsigned gx, unsigned gy, unsigned gz, unsigned bx, unsigned by, unsigned bz, unsigned shm,
                           void *s, void **p, void **x) {
    uint64_t w = now_ns(CLOCK_MONOTONIC);
    herr r = ((herr (*)(void *, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, void *, void **, void **))
              sym(F_MODLAUNCH))(f, gx, gy, gz, bx, by, bz, shm, s, p, x);
    REC(F_MODLAUNCH, w, 0, 0); return r;
}
herr hipMemcpyAsync(void *d, const void *src, size_t n, int k, void *s) {
    uint64_t w = now_ns(CLOCK_MONOTONIC), c = now_ns(CLOCK_THREAD_CPUTIME_ID);
    herr r = ((herr (*)(void *, const void *, size_t, int, void *))sym(F_MEMCPYASYNC))(d, src, n, k, s); REC(F_MEMCPYASYNC, w, c, 1); return r;
}
herr hipMemcpy(void *d, const void *src, size_t n, int k) {
    uint64_t w = now_ns(CLOCK_MONOTONIC), c = now_ns(CLOCK_THREAD_CPUTIME_ID);
    herr r = ((herr (*)(void *, const void *, size_t, int))sym(F_MEMCPY))(d, src, n, k); REC(F_MEMCPY, w, c, 1); return r;
}
herr hipMemcpy2DAsync(void *d, size_t dp, const void *src, size_t sp, size_t wd, size_t h, int k, void *s) {
    uint64_t w = now_ns(CLOCK_MONOTONIC), c = now_ns(CLOCK_THREAD_CPUTIME_ID);
    herr r = ((herr (*)(void *, size_t, const void *, size_t, size_t, size_t, int, void *))sym(F_MEMCPY2DASYNC))(d, dp, src, sp, wd, h, k, s);
    REC(F_MEMCPY2DASYNC, w, c, 1); return r;
}
herr hipMemsetAsync(void *d, int v, size_t n, void *s) {
    uint64_t w = now_ns(CLOCK_MONOTONIC), c = now_ns(CLOCK_THREAD_CPUTIME_ID);
    herr r = ((herr (*)(void *, int, size_t, void *))sym(F_MEMSETASYNC))(d, v, n, s); REC(F_MEMSETASYNC, w, c, 1); return r;
}
herr hipEventRecord(void *e, void *s) {
    uint64_t w = now_ns(CLOCK_MONOTONIC), c = now_ns(CLOCK_THREAD_CPUTIME_ID);
    herr r = ((herr (*)(void *, void *))sym(F_EVENTRECORD))(e, s); REC(F_EVENTRECORD, w, c, 1); return r;
}
herr hipStreamWaitEvent(void *s, void *e, unsigned fl) {
    uint64_t w = now_ns(CLOCK_MONOTONIC), c = now_ns(CLOCK_THREAD_CPUTIME_ID);
    herr r = ((herr (*)(void *, void *, unsigned))sym(F_STREAMWAITEVENT))(s, e, fl); REC(F_STREAMWAITEVENT, w, c, 1); return r;
}
herr hipStreamBeginCapture(void *s, int m) {
    uint64_t w = now_ns(CLOCK_MONOTONIC), c = now_ns(CLOCK_THREAD_CPUTIME_ID);
    herr r = ((herr (*)(void *, int))sym(F_BEGINCAPTURE))(s, m); REC(F_BEGINCAPTURE, w, c, 1); return r;
}
herr hipStreamEndCapture(void *s, void **g) {
    uint64_t w = now_ns(CLOCK_MONOTONIC), c = now_ns(CLOCK_THREAD_CPUTIME_ID);
    herr r = ((herr (*)(void *, void **))sym(F_ENDCAPTURE))(s, g); REC(F_ENDCAPTURE, w, c, 1); return r;
}
herr hipGraphExecUpdate(void *ex, void *g, void **en, int *res) {
    uint64_t w = now_ns(CLOCK_MONOTONIC), c = now_ns(CLOCK_THREAD_CPUTIME_ID);
    herr r = ((herr (*)(void *, void *, void **, int *))sym(F_GRAPHEXECUPDATE))(ex, g, en, res); REC(F_GRAPHEXECUPDATE, w, c, 1); return r;
}
herr hipGraphInstantiate(void **ex, void *g, void *en, char *log, size_t sz) {
    uint64_t w = now_ns(CLOCK_MONOTONIC), c = now_ns(CLOCK_THREAD_CPUTIME_ID);
    herr r = ((herr (*)(void **, void *, void *, char *, size_t))sym(F_GRAPHINSTANTIATE))(ex, g, en, log, sz); REC(F_GRAPHINSTANTIATE, w, c, 1); return r;
}
herr hipGraphDestroy(void *g) {
    uint64_t w = now_ns(CLOCK_MONOTONIC), c = now_ns(CLOCK_THREAD_CPUTIME_ID);
    herr r = ((herr (*)(void *))sym(F_GRAPHDESTROY))(g); REC(F_GRAPHDESTROY, w, c, 1); return r;
}
herr hipSetDevice(int d) {
    static int flags_done = 0;
    uint64_t w = now_ns(CLOCK_MONOTONIC);
    herr r = ((herr (*)(int))sym(F_SETDEVICE))(d);
    if (!flags_done && devflags >= 0) {
        flags_done = 1;
        real_setdevflags = rsym("hipSetDeviceFlags");
        herr fr = real_setdevflags ? real_setdevflags((unsigned)devflags) : -1;
        fprintf(stderr, "hipshim: hipSetDeviceFlags(%d) on device %d -> %d\n", devflags, d, fr);
    }
    REC(F_SETDEVICE, w, 0, 0); return r;
}
// ggml_cuda_init's first HIP call; ggml only calls hipSetDevice when the current device differs, so the device flags lever is
// applied here, before any stream or queue exists (as a ggml patch in ggml_cuda_init would).
herr hipGetDeviceCount(int *n) {
    static herr (*f)(int *) = NULL; static int done = 0;
    if (!f) f = rsym("hipGetDeviceCount");
    herr r = f(n);
    if (!done && devflags >= 0 && r == 0) {
        done = 1;
        herr (*sd)(int) = rsym("hipSetDevice"); real_setdevflags = rsym("hipSetDeviceFlags");
        for (int i = 0; i < *n; i++) {
            herr a = sd ? sd(i) : -1, b = real_setdevflags ? real_setdevflags((unsigned)devflags) : -1;
            fprintf(stderr, "hipshim: hipGetDeviceCount hook: hipSetDevice(%d) -> %d, hipSetDeviceFlags(%d) -> %d\n", i, a, devflags, b);
        }
        if (sd) sd(0);
    }
    return r;
}
herr hipGetDevice(int *d) {
    uint64_t w = now_ns(CLOCK_MONOTONIC);
    herr r = ((herr (*)(int *))sym(F_GETDEVICE))(d); REC(F_GETDEVICE, w, 0, 0); return r;
}
herr hipGetLastError(void) {
    uint64_t w = now_ns(CLOCK_MONOTONIC);
    herr r = ((herr (*)(void))sym(F_GETLASTERROR))(); REC(F_GETLASTERROR, w, 0, 0); return r;
}
