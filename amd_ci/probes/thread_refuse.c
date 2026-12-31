// LD_PRELOAD: refuses threads that ggml_cuda_staged_copy starts. THREAD_REFUSE=all, or N: every Nth
#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <execinfo.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <stdatomic.h>
static atomic_int n_seen, n_refused;
int pthread_create(pthread_t * t, const pthread_attr_t * a, void * (*f)(void *), void * arg) {
    static int (*real)(pthread_t *, const pthread_attr_t *, void * (*)(void *), void *);
    if (!real) real = dlsym(RTLD_NEXT, "pthread_create");
    const char * m = getenv("THREAD_REFUSE");
    if (m) {
        void * bt[14];
        const int n = backtrace(bt, 14);
        for (int i = 1; i < n; i++) {
            Dl_info d;
            if (dladdr(bt[i], &d) && d.dli_sname && strstr(d.dli_sname, "staged_copy")) {
                const int k = atomic_fetch_add(&n_seen, 1) + 1;
                if (!strcmp(m, "all") || k % atoi(m) == 0) { atomic_fetch_add(&n_refused, 1); return EAGAIN; }
                break;
            }
        }
    }
    return real(t, a, f, arg);
}
__attribute__((destructor)) static void done(void) { if (n_seen) fprintf(stderr, "thread_refuse: %d of %d refused\n", n_refused, n_seen); }
