// zmm.cpp LIBAMDHIP64 SECONDS : does a process that copies with ROCm lose AVX-512 registers? Threads fill all 32, wait, touch new memory, and look again.
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <sys/mman.h>
#include <thread>
#include <vector>
#include <chrono>
static std::atomic<bool> stop{false}; static std::atomic<uint64_t> rounds{0}, lost{0};
#define L(n) "vmovdqu64 64*" #n "(%0), %%zmm" #n "\n"
#define S(n) "vmovdqu64 %%zmm" #n ", 64*" #n "(%1)\n"
#define A32(X) X(0) X(1) X(2) X(3) X(4) X(5) X(6) X(7) X(8) X(9) X(10) X(11) X(12) X(13) X(14) X(15) X(16) X(17) X(18) X(19) X(20) X(21) X(22) X(23) X(24) X(25) X(26) X(27) X(28) X(29) X(30) X(31)
static void work(int t) {
    alignas(64) uint32_t in[512], out[512]; for (int i = 0; i < 512; i++) in[i] = 0x9e3779b9u*(i + 1) + t; uint64_t r = 0; const size_t P = 1 << 20; char * m = nullptr; size_t at = P;
    while (!stop) {
        if (at + 4096 > P) { if (m) munmap(m, P); m = (char *) mmap(nullptr, P, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0); at = 0; }
        char * page = m + at; at += 4096; uint64_t n = (r % 64 == 0) ? 20000 : 50; if (r % 4096 == 0) std::this_thread::sleep_for(std::chrono::microseconds(200));
        asm volatile(A32(L) "movb $1, (%2)\n" "1: pause\n dec %3\n jnz 1b\n" A32(S) : : "r"(in), "r"(out), "r"(page), "r"(n) : "memory", "cc",
            "xmm0","xmm1","xmm2","xmm3","xmm4","xmm5","xmm6","xmm7","xmm8","xmm9","xmm10","xmm11","xmm12","xmm13","xmm14","xmm15","xmm16","xmm17","xmm18","xmm19","xmm20","xmm21","xmm22","xmm23","xmm24","xmm25","xmm26","xmm27","xmm28","xmm29","xmm30","xmm31");
        if (memcmp(in, out, sizeof in)) { if (lost++ < 5) { for (int i = 0; i < 512; i++) if (in[i] != out[i]) { printf("ZMM lost: thread %d round %llu register %d lane %d %08x instead of %08x\n", t, (unsigned long long) r, i/16, i%16, out[i], in[i]); break; } } }
        r++;
    }
    rounds += r;
}
int main(int c, char ** v) {
    double sec = c > 2 ? atof(v[2]) : 20; void * h = c > 1 && v[1][0] != '-' ? dlopen(v[1], RTLD_NOW) : nullptr; if (c > 1 && v[1][0] != '-' && !h) { printf("ZMM no HIP: %s\n", dlerror()); return 2; }
    std::vector<std::thread> T; for (unsigned i = 0; i < std::max(2u, std::thread::hardware_concurrency() - 2); i++) T.emplace_back(work, i);
    auto t0 = std::chrono::steady_clock::now(); uint64_t copies = 0, wrong = 0; int rc = 0; auto left = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < sec; };
    if (h) {
        auto mal = (int (*)(void **, size_t)) dlsym(h, "hipMalloc"); auto cpy = (int (*)(void *, const void *, size_t, int, void *)) dlsym(h, "hipMemcpyAsync"); auto syn = (int (*)(void *)) dlsym(h, "hipStreamSynchronize"); auto set = (int (*)(void *, int, size_t, void *)) dlsym(h, "hipMemsetD8Async"); if (!set) set = (int (*)(void *, int, size_t, void *)) dlsym(h, "hipMemsetAsync"); void * d; const size_t N = 1 << 20; rc = mal(&d, N); std::vector<uint8_t> a(N), b(N); size_t sz[] = {12, 12288, 36864, N};
        while (left() && !rc) for (size_t n : sz) { for (size_t i = 0; i < n; i += 1 + n/4096) a[i] = (uint8_t) (i*7 + copies); rc |= cpy(d, a.data(), n, 1, (void *) 2); rc |= syn((void *) 2); rc |= cpy(b.data(), d, n, 2, (void *) 2); rc |= syn((void *) 2); for (size_t i = 0; i < n; i += 1 + n/4096) wrong += a[i] != b[i]; copies++; }
    } else while (left()) std::this_thread::sleep_for(std::chrono::milliseconds(50));
    stop = true; for (auto & t : T) t.join(); printf("ZMM %s: %llu rounds on %zu threads, registers lost in %llu, copies %llu, wrong bytes %llu, rc %d\n", h ? "beside ROCm copies" : "alone", (unsigned long long) rounds, T.size(), (unsigned long long) lost, (unsigned long long) copies, (unsigned long long) wrong, rc); fflush(stdout); _Exit(0);
}
