// Row 410: how fast do the rows of a lazily mapped lookup table arrive from a cold disk?
// table: 160 million rows of 72 bytes, 16 hashed rows per token (as Qwen4's per-layer embedding). usage: lazyread FILE [reps] [gen] [arms]
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <string>
#include <thread>
#include <vector>
#ifdef _WIN32
#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0A00
#endif
#define NOMINMAX
#include <windows.h>
#include <psapi.h>
#include <winioctl.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/uio.h>
#ifdef __linux__
#include <sys/syscall.h>
#include <sys/sysmacros.h>
#endif
#include <unistd.h>
#endif
using clk = std::chrono::steady_clock;
static double ms(clk::time_point a) { return std::chrono::duration<double, std::milli>(clk::now() - a).count(); }
#ifndef VOC_N
#define VOC_N 10000000
#endif
static const uint64_t ROW = 72, VOC = VOC_N, HEADS = 16, TBL = ROW*VOC*HEADS, PG = 4096;
static const int UB = 1024, NUB = 8, GATHER_T = 12;
static int GROUP = 1; // ubatches whose rows are needed at once (r15 computes up to 4 together)
static double GPU_MS = 160; // compute time of one ubatch, the disk can work meanwhile
static uint64_t rs = 88172645463325252ull;
static uint64_t rnd() { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return rs; }
static char * base = nullptr;
static uint64_t sum_sink = 0;
struct dstat { double mb = -1, n = 0, ms = 0; }; // counters of the drive: MB read, reads, sum of the time of all reads

#ifdef _WIN32
static HANDLE hf, hm;
static bool gen(const char * f) {
    HANDLE h = CreateFileA(f, GENERIC_WRITE, 0, NULL, CREATE_ALWAYS, FILE_FLAG_NO_BUFFERING | FILE_FLAG_WRITE_THROUGH, NULL); if (h == INVALID_HANDLE_VALUE) return false;
    const size_t B = 8 << 20; uint64_t * b = (uint64_t *) VirtualAlloc(NULL, B, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    for (uint64_t o = 0; o < TBL; o += B) { for (size_t i = 0; i < B/8; i++) b[i] = rnd(); DWORD w; if (!WriteFile(h, b, B, &w, NULL) || w != B) return false; }
    CloseHandle(h); return true;
}
static void map_open(const char * f, int) {
    hf = CreateFileA(f, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, 0, NULL); hm = CreateFileMappingA(hf, NULL, PAGE_READONLY, 0, 0, NULL); base = (char *) MapViewOfFile(hm, FILE_MAP_READ, 0, 0, 0);
    if (!base) { printf("map failed %lu\n", GetLastError()); exit(1); }
}
static void map_close() { UnmapViewOfFile(base); CloseHandle(hm); CloseHandle(hf); }
static const char * cold(const char * f) { // drop the standby pages: needs admin rights; the unbuffered open drops the pages of this file
    HANDLE t; const char * how = "unbuffered open";
    if (OpenProcessToken(GetCurrentProcess(), TOKEN_ADJUST_PRIVILEGES, &t)) {
        TOKEN_PRIVILEGES p; p.PrivilegeCount = 1; p.Privileges[0].Attributes = SE_PRIVILEGE_ENABLED;
        if (LookupPrivilegeValueA(NULL, "SeProfileSingleProcessPrivilege", &p.Privileges[0].Luid)) AdjustTokenPrivileges(t, FALSE, &p, 0, NULL, NULL);
        typedef LONG (NTAPI * F)(INT, PVOID, ULONG); F nt = (F)(void *) GetProcAddress(GetModuleHandleA("ntdll.dll"), "NtSetSystemInformation"); int cmd = 4; // MemoryPurgeStandbyList
        if (nt && nt(80, &cmd, sizeof(cmd)) >= 0) how = "standby list purged";
        CloseHandle(t);
    }
    HANDLE h = CreateFileA(f, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, FILE_FLAG_NO_BUFFERING, NULL); if (h != INVALID_HANDLE_VALUE) CloseHandle(h);
    return how;
}
static HANDLE hdisk = INVALID_HANDLE_VALUE, hd = INVALID_HANDLE_VALUE; static char fname[600];
static dstat disk_stat() { dstat d; DISK_PERFORMANCE p; DWORD n; if (DeviceIoControl(hdisk, IOCTL_DISK_PERFORMANCE, NULL, 0, &p, sizeof(p), &n, NULL)) { d.mb = p.BytesRead.QuadPart/1e6; d.n = p.ReadCount; d.ms = p.ReadTime.QuadPart/1e4; } return d; }
static void disk_open(const char * f) {
    char full[600], v[16]; GetFullPathNameA(f, 600, full, NULL); snprintf(fname, 600, "%s", full); snprintf(v, 16, "\\\\.\\%c:", full[0]); hdisk = CreateFileA(v, 0, FILE_SHARE_READ | FILE_SHARE_WRITE, NULL, OPEN_EXISTING, 0, NULL);
    hd = CreateFileA(f, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, FILE_FLAG_NO_BUFFERING, NULL); if (hd == INVALID_HANDLE_VALUE) printf("direct open failed\n");
}
static void disk_close() { CloseHandle(hd); }
static bool direct_read(void * b, uint64_t p) { thread_local HANDLE hd = CreateFileA(fname, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, FILE_FLAG_NO_BUFFERING, NULL); OVERLAPPED o{}; o.Offset = (DWORD) (p*PG); o.OffsetHigh = (DWORD) ((p*PG) >> 32); DWORD n; return ReadFile(hd, b, PG, &n, &o) && n == PG; }
[[maybe_unused]] static size_t resident(const std::vector<uint64_t> & pg) { size_t n = 0; for (uint64_t p : pg) { PSAPI_WORKING_SET_EX_INFORMATION w; w.VirtualAddress = base + p*PG; if (QueryWorkingSetEx(GetCurrentProcess(), &w, sizeof(w)) && w.VirtualAttributes.Valid) n++; } return n; }
static void pf_today(const std::vector<uint64_t> & pg) {
    std::vector<WIN32_MEMORY_RANGE_ENTRY> e; for (uint64_t p : pg) { if (!e.empty() && (char *) e.back().VirtualAddress + e.back().NumberOfBytes == base + p*PG) e.back().NumberOfBytes += PG; else e.push_back({ base + p*PG, PG }); }
    if (!e.empty() && !PrefetchVirtualMemory(GetCurrentProcess(), e.size(), e.data(), 0)) printf("PrefetchVirtualMemory failed %lu\n", GetLastError());
}
[[maybe_unused]] static bool pf_vec(const std::vector<uint64_t> &) { return false; }
[[maybe_unused]] static void rd_page(uint64_t p) { volatile char c = base[p*PG]; (void) c; }
#else
static int fd = -1, fdr = -1;
static bool gen(const char * f) {
    int d = open(f, O_CREAT | O_TRUNC | O_WRONLY, 0644); if (d < 0) return false;
    const size_t B = 8 << 20; std::vector<uint64_t> b(B/8);
    for (uint64_t o = 0; o < TBL; o += B) { for (auto & x : b) x = rnd(); if (write(d, b.data(), B) != (ssize_t) B) return false; if (o % (1ull << 30) == 0) fsync(d); }
    fsync(d); close(d); return true;
}
static void map_open(const char * f, int advice) {
    fd = open(f, O_RDONLY); fdr = open(f, O_RDONLY);
#ifdef __linux__
    posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL); posix_fadvise(fdr, 0, 0, POSIX_FADV_RANDOM); // the loader opens the file like fd
#endif
    base = (char *) mmap(NULL, TBL, PROT_READ, MAP_SHARED, fd, 0); if (base == MAP_FAILED) { perror("mmap"); exit(1); }
    posix_madvise(base, TBL, advice == 0 ? POSIX_MADV_RANDOM : POSIX_MADV_NORMAL);
}
static void map_close() { munmap(base, TBL); close(fd); close(fdr); }
static const char * cold(const char * f) {
#ifdef __linux__
    int d = open(f, O_RDONLY); fsync(d); posix_fadvise(d, 0, 0, POSIX_FADV_DONTNEED); close(d); return "fadvise DONTNEED";
#else
    int d = open(f, O_RDONLY); void * m = mmap(NULL, TBL, PROT_READ, MAP_SHARED, d, 0); msync(m, TBL, MS_INVALIDATE); munmap(m, TBL); close(d); return "msync MS_INVALIDATE";
#endif
}
static int fdd = -1; static dev_t fdev;
static dstat disk_stat() {
    dstat d;
#ifdef __linux__
    char p[100]; snprintf(p, 100, "/sys/dev/block/%u:%u/stat", major(fdev), minor(fdev)); FILE * f = fopen(p, "r"); double n, m, s, t; if (!f) return d; if (fscanf(f, "%lf %lf %lf %lf", &n, &m, &s, &t) == 4) { d.mb = s*512/1e6; d.n = n; d.ms = t; } fclose(f);
#endif
    return d;
}
static void disk_open(const char * f) {
    struct stat st; stat(f, &st); fdev = st.st_dev;
#ifdef __linux__
    fdd = open(f, O_RDONLY | O_DIRECT); char p[200], l[600]; snprintf(p, 200, "/sys/dev/block/%u:%u", major(fdev), minor(fdev)); ssize_t n = readlink(p, l, 599); if (n <= 0 && !stat("/etc/hosts", &st)) { fdev = st.st_dev; snprintf(p, 200, "/sys/dev/block/%u:%u", major(fdev), minor(fdev)); n = readlink(p, l, 599); } // container: this bind mount lies on the real drive
    if (n > 0) { l[n] = 0; printf("drive %s\n", l); } else printf("drive counters not available (device %u:%u)\n", major(fdev), minor(fdev));
#else
    fdd = open(f, O_RDONLY); fcntl(fdd, F_NOCACHE, 1);
#endif
    if (fdd < 0) printf("direct open failed\n");
}
static void disk_close() { close(fdd); }
static bool direct_read(void * b, uint64_t p) { return pread(fdd, b, PG, p*PG) == (ssize_t) PG; }
[[maybe_unused]] static double proc_mb() {
#ifdef __linux__
    FILE * f = fopen("/proc/self/io", "r"); char l[200]; double v = -1; if (!f) return v; while (fgets(l, 200, f)) if (!strncmp(l, "read_bytes:", 11)) v = atof(l + 11)/1e6; fclose(f); return v;
#else
    return -1;
#endif
}
[[maybe_unused]] static size_t resident(const std::vector<uint64_t> & pg) {
    size_t n = 0; for (uint64_t p : pg) {
#ifdef __linux__
        unsigned char v = 0;
#else
        char v = 0;
#endif
        if (!mincore(base + p*PG, PG, &v) && (v & 1)) n++; } return n;
}
static void pf_today(const std::vector<uint64_t> & pg) {
    for (size_t i = 0; i < pg.size();) { size_t j = i + 1; while (j < pg.size() && pg[j] == pg[j - 1] + 1) j++; if (madvise(base + pg[i]*PG, (j - i)*PG, MADV_WILLNEED)) { perror("madvise"); return; } i = j; }
}
[[maybe_unused]] static bool pf_vec(const std::vector<uint64_t> & pg) { // one system call for up to 1024 ranges
#if defined(__linux__) && defined(SYS_process_madvise) && defined(SYS_pidfd_open)
    static int pfd = syscall(SYS_pidfd_open, getpid(), 0); std::vector<iovec> v; bool ok = true;
    auto flush = [&] { if (v.empty()) return; size_t want = 0; for (auto & x : v) want += x.iov_len; ssize_t r = syscall(SYS_process_madvise, pfd, v.data(), v.size(), MADV_WILLNEED, 0); if (r != (ssize_t) want) { static int once = printf("process_madvise returned %zd of %zu, errno %d\n", r, want, errno); (void) once; ok = false; } v.clear(); };
    for (uint64_t p : pg) { v.push_back({ base + p*PG, PG }); if (v.size() == 1024) { flush(); if (!ok) return false; } }
    flush(); return ok;
#else
    (void) pg; return false;
#endif
}
[[maybe_unused]] static void rd_page(uint64_t p) { char c[64]; if (pread(fdr, c, 64, p*PG) < 0) perror("pread"); }
#endif

static void par(int n, const std::function<void(int)> & f) { std::vector<std::thread> t; for (int i = 1; i < n; i++) t.emplace_back(f, i); f(0); for (auto & x : t) x.join(); }
[[maybe_unused]] static void pf_threads(const std::vector<uint64_t> & pg, int n) { std::atomic<size_t> k{0}; par(n, [&](int) { for (size_t i; (i = k.fetch_add(8)) < pg.size();) for (size_t j = i; j < std::min(i + 8, pg.size()); j++) rd_page(pg[j]); }); }
[[maybe_unused]] static void probe(int thr, int per) { // what the drive can do: 4 KB random reads past the cache
    std::vector<std::vector<char>> b(thr, std::vector<char>(2*PG)); std::vector<uint64_t> p((size_t) thr*per); for (auto & x : p) x = rnd() % (TBL/PG); std::atomic<int> bad{0}; auto t = clk::now();
    par(thr, [&](int i) { char * q = (char *) (((uintptr_t) b[i].data() + PG - 1)/PG*PG); for (int k = 0; k < per; k++) if (!direct_read(q, p[(size_t) i*per + k])) bad++; });
    const double d = ms(t); printf("DRIVE 4 KB random reads, %2d at a time: %7.0f per second, %5.0f MB/s, %.3f ms each%s\n", thr, thr*per/d*1e3, thr*per*PG/1e3/d, d/per, bad ? " FAILED" : "");
}
static std::vector<uint64_t> pages(const std::vector<uint64_t> & rows, size_t a, size_t b) { std::vector<uint64_t> p; for (size_t i = a; i < b; i++) { p.push_back(rows[i]*ROW/PG); p.push_back((rows[i]*ROW + ROW - 1)/PG); } std::sort(p.begin(), p.end()); p.erase(std::unique(p.begin(), p.end()), p.end()); return p; }


// several prompts in one mapping, as in a server that keeps running: are the pages there when the rows are used?
int main(int argc, char ** argv) {
    setvbuf(stdout, NULL, _IONBF, 0); if (argc < 3) return 2; const char * f = argv[1]; const double gpu = atof(argv[2]); const bool g = argc > 3 && atoi(argv[3]);
    if (g && !gen(f)) { printf("cannot write the file\n"); return 1; }
    disk_open(f); struct A { const char * n; int ahead, split, part; };
    const A arms[] = { { "today", 0, 1, 1024 }, { "ahead, 4 calls", 1, 4, 512 }, { "ahead, 1 call", 1, 1, 512 }, { "ahead, 1 call, 1024", 1, 1, 1024 }, { "ahead, 8 calls", 1, 8, 1024 }, { "ahead, 4 calls, again before use", 2, 4, 512 }, { "today, 4 calls", 0, 4, 1024 } };
    for (int rep = 0; rep < 2; rep++) for (const A & a : arms) {
        const char * how = cold(f); map_open(f, 0); rs = 1234567 + rep*7919;
        for (int prompt = 0; prompt < 4; prompt++) {
            const size_t per = UB*HEADS; std::vector<uint64_t> rows(per*NUB); for (size_t i = 0; i < rows.size(); i++) rows[i] = (i % HEADS)*VOC + rnd() % VOC;
            auto pre = [&](std::vector<uint64_t> p) { par(a.split, [&](int i) { const size_t n = p.size(), T = a.split; pf_today(std::vector<uint64_t>(p.begin() + n*i/T, p.begin() + n*(i + 1)/T)); }); };
            const dstat s0 = disk_stat(); auto t0 = clk::now(); std::atomic<double> done{0}; std::thread bg; double call = 0, use = 0, mb_use = 0, n_use = 0;
            if (a.ahead) bg = std::thread([&] { const size_t step = (size_t) a.part*HEADS; for (size_t o = per; o < rows.size(); o += step) pre(pages(rows, o, std::min(rows.size(), o + step))); done = ms(t0); });
            for (int u = 0; u < NUB; u++) {
                auto t = clk::now(); if (!a.ahead || !u || a.ahead == 2) pre(pages(rows, u*per, (u + 1)*per)); call += ms(t);
                const dstat s1 = disk_stat(); t = clk::now();
                par(GATHER_T, [&](int i) { uint64_t x = 0; for (size_t k = u*per + i; k < (size_t) (u + 1)*per; k += GATHER_T) x += (unsigned char) base[rows[k]*ROW]; static std::atomic<uint64_t> z; z += x; });
                use += ms(t); const dstat s2 = disk_stat(); if (u) { mb_use += s2.mb - s1.mb; n_use += s2.n - s1.n; }
                std::this_thread::sleep_for(std::chrono::duration<double, std::milli>(gpu));
            }
            if (a.ahead) bg.join(); const dstat s3 = disk_stat();
            printf("gpu %4.0f | %-34s | rep %d prompt %d | calls %5.0f ms, use %5.0f ms, thread done after %5.0f ms | read %4.0f MB in %6.0f reads, while in use %4.0f MB in %6.0f reads | %s\n", gpu, a.n, rep, prompt, call, use, (double) done, s3.mb - s0.mb, s3.n - s0.n, mb_use, n_use, how);
        }
        map_close();
    }
    printf("ALL DONE\n"); return 0;
}
