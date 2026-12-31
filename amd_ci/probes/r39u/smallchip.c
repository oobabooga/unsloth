/* Test only: stands in for vulkan-1.dll beside the engine and makes the graphics chip as small as on a PC with less RAM.
   SMALLCHIP_MIB = memory of the chip as the driver reports it; SMALLCHIP_OTHERS_MIB = taken by other programs, which the driver does not report; SMALLCHIP_LOG = file. */
#include <windows.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
typedef void (*Fn)(void); typedef unsigned long long u64; typedef unsigned int u32;
typedef struct { u32 flags, heap; } Type; typedef struct { u64 size; u32 flags, pad; } Heap;
typedef struct { u32 nt; Type t[32]; u32 nh; Heap h[16]; } Props;
typedef struct { u32 s; void *next; Props p; } Props2;
typedef struct { u32 s; void *next; u64 budget[16], usage[16]; } Budget;
typedef struct { u32 s; void *next; u64 size; u32 type; } Alloc;
typedef Fn (*GPA)(void *, const char *);
static HMODULE dll; static GPA gipa, gdpa; static void (*mp)(void *, Props *); static void (*mp2)(void *, Props2 *);
static int (*am)(void *, const Alloc *, const void *, void **); static void (*fm)(void *, void *, const void *);
static CRITICAL_SECTION cs; static Props real, small; static int have; static u64 cap, others, used[16], total, peak;
static struct { void *m; u64 n; u32 h; } L[65536]; static int nl; static char logf_[600];
static void say(const char *f, u64 a, u64 b, u64 c, u64 d) { FILE *o; if (!logf_[0] || !(o = fopen(logf_, "a"))) return; fprintf(o, f, a >> 20, b >> 20, c >> 20, d >> 20); fputc('\n', o); fclose(o); }
static void init(void) {
    char p[600]; if (dll) return; GetSystemDirectoryA(p, 500); strcat(p, "\\vulkan-1.dll"); dll = LoadLibraryA(p);
    gipa = (GPA)(void *)GetProcAddress(dll, "vkGetInstanceProcAddr"); gdpa = (GPA)(void *)GetProcAddress(dll, "vkGetDeviceProcAddr");
    mp = (void *)GetProcAddress(dll, "vkGetPhysicalDeviceMemoryProperties"); mp2 = (void *)GetProcAddress(dll, "vkGetPhysicalDeviceMemoryProperties2");
    am = (void *)GetProcAddress(dll, "vkAllocateMemory"); fm = (void *)GetProcAddress(dll, "vkFreeMemory");
    if (GetEnvironmentVariableA("SMALLCHIP_MIB", p, 500)) cap = strtoull(p, 0, 10) << 20;
    if (GetEnvironmentVariableA("SMALLCHIP_OTHERS_MIB", p, 500)) others = strtoull(p, 0, 10) << 20;
    if (!GetEnvironmentVariableA("SMALLCHIP_LOG", logf_, 599)) logf_[0] = 0;
}
static u64 sum(const Props *p) { u64 s = 0; for (u32 i = 0; i < p->nh; i++) s += p->h[i].size; return s; }
static u64 scale(u64 v, u64 whole) { return (u64)((double)v * ((double)cap / (double)whole)) & ~0xFFFFFULL; }
static void shrink(Props *p) {
    u64 s = sum(p); if (!cap || s <= cap) return;
    EnterCriticalSection(&cs); if (!have) { real = *p; have = 1; }
    for (u32 i = 0; i < p->nh; i++) p->h[i].size = scale(p->h[i].size, s);
    small = *p; LeaveCriticalSection(&cs);
}
static void my_mp(void *d, Props *p) { mp(d, p); shrink(p); }
static void my_mp2(void *d, Props2 *q) {
    mp2(d, q); u64 s = sum(&q->p); if (!cap || s <= cap) return;
    for (Budget *b = q->next; b; b = b->next) if (b->s == 1000237000) for (u32 i = 0; i < q->p.nh; i++) { b->budget[i] = scale(b->budget[i], s); b->usage[i] = used[i]; }
    shrink(&q->p);
}
static int my_am(void *d, const Alloc *a, const void *c, void **m) {
    u32 h = 0; int no = 0;
    EnterCriticalSection(&cs);
    if (have && a->type < real.nt) { h = real.t[a->type].heap; no = used[h] + a->size > small.h[h].size || total + a->size + others > cap; }
    if (!no) { used[h] += a->size; total += a->size; }
    LeaveCriticalSection(&cs);
    if (no) { say("refused %llu MiB: %llu of it used, %llu in this heap, chip %llu", a->size, total, used[h], cap); return -2; }
    int r = am(d, a, c, m);
    EnterCriticalSection(&cs);
    if (r) { used[h] -= a->size; total -= a->size; }
    else { if (nl < 65536) { L[nl].m = *m; L[nl].n = a->size; L[nl++].h = h; } if (total > peak + (64ULL << 20)) { peak = total; say("peak %llu MiB, this block %llu, others %llu, chip %llu", total, a->size, others, cap); } }
    LeaveCriticalSection(&cs); return r;
}
static void my_fm(void *d, void *m, const void *c) {
    fm(d, m, c); EnterCriticalSection(&cs);
    for (int i = nl - 1; m && i >= 0; i--) if (L[i].m == m) { used[L[i].h] -= L[i].n; total -= L[i].n; L[i] = L[--nl]; break; }
    LeaveCriticalSection(&cs);
}
static Fn mine(const char *n) {
    if (!cap) return 0;
    if (!strcmp(n, "vkGetPhysicalDeviceMemoryProperties")) return (Fn)my_mp;
    if (!strcmp(n, "vkGetPhysicalDeviceMemoryProperties2") || !strcmp(n, "vkGetPhysicalDeviceMemoryProperties2KHR")) return (Fn)my_mp2;
    if (!strcmp(n, "vkAllocateMemory")) return (Fn)my_am;
    if (!strcmp(n, "vkFreeMemory")) return (Fn)my_fm;
    return 0;
}
#define X __declspec(dllexport)
X Fn vkGetInstanceProcAddr(void *i, const char *n);
X Fn vkGetDeviceProcAddr(void *d, const char *n) { init(); Fn f = mine(n); if (f) return f; if (!strcmp(n, "vkGetDeviceProcAddr")) return (Fn)vkGetDeviceProcAddr; return gdpa(d, n); }
X Fn vkGetInstanceProcAddr(void *i, const char *n) {
    init(); Fn f = mine(n); if (f) return f;
    if (!strcmp(n, "vkGetInstanceProcAddr")) return (Fn)vkGetInstanceProcAddr;
    if (!strcmp(n, "vkGetDeviceProcAddr")) return (Fn)vkGetDeviceProcAddr;
    return gipa(i, n);
}
X void vkGetPhysicalDeviceFeatures2(void *g, void *f) { init(); ((void (*)(void *, void *))(void *)GetProcAddress(dll, "vkGetPhysicalDeviceFeatures2"))(g, f); }
X void vkCmdCopyBuffer(void *c, void *a, void *b, u32 n, const void *r) { static void (*f)(void *, void *, void *, u32, const void *); init(); if (!f) f = (void *)GetProcAddress(dll, "vkCmdCopyBuffer"); f(c, a, b, n, r); }
/* chipmem.py calls these by name */
X int vkAllocateMemory(void *d, const Alloc *a, const void *c, void **m) { init(); return cap ? my_am(d, a, c, m) : am(d, a, c, m); }
X void vkGetPhysicalDeviceMemoryProperties2(void *g, Props2 *p) { init(); if (cap) my_mp2(g, p); else mp2(g, p); }
#define PASS(name, args, call) X int name args { init(); return ((int (*) args)(void *)GetProcAddress(dll, #name)) call; }
PASS(vkCreateInstance, (const void *a, const void *b, void **c), (a, b, c))
PASS(vkEnumeratePhysicalDevices, (void *a, u32 *b, void **c), (a, b, c))
PASS(vkCreateDevice, (void *a, const void *b, const void *c, void **d), (a, b, c, d))
PASS(vkMapMemory, (void *a, void *b, u64 c, u64 d, u32 e, void **f), (a, b, c, d, e, f))
BOOL WINAPI DllMain(HINSTANCE h, DWORD why, LPVOID x) { if (why == DLL_PROCESS_ATTACH) InitializeCriticalSection(&cs); return TRUE; }
