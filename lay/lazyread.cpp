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
static size_t resident(const std::vector<uint64_t> & pg) { size_t n = 0; for (uint64_t p : pg) { PSAPI_WORKING_SET_EX_INFORMATION w; w.VirtualAddress = base + p*PG; if (QueryWorkingSetEx(GetCurrentProcess(), &w, sizeof(w)) && w.VirtualAttributes.Valid) n++; } return n; }
static void pf_today(const std::vector<uint64_t> & pg) {
    std::vector<WIN32_MEMORY_RANGE_ENTRY> e; for (uint64_t p : pg) { if (!e.empty() && (char *) e.back().VirtualAddress + e.back().NumberOfBytes == base + p*PG) e.back().NumberOfBytes += PG; else e.push_back({ base + p*PG, PG }); }
    if (!e.empty() && !PrefetchVirtualMemory(GetCurrentProcess(), e.size(), e.data(), 0)) printf("PrefetchVirtualMemory failed %lu\n", GetLastError());
}
static bool pf_vec(const std::vector<uint64_t> &) { return false; }
static void rd_page(uint64_t p) { volatile char c = base[p*PG]; (void) c; }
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
static size_t resident(const std::vector<uint64_t> & pg) {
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
static bool pf_vec(const std::vector<uint64_t> & pg) { // one system call for up to 1024 ranges
#if defined(__linux__) && defined(SYS_process_madvise) && defined(SYS_pidfd_open)
    static int pfd = syscall(SYS_pidfd_open, getpid(), 0); std::vector<iovec> v; bool ok = true;
    auto flush = [&] { if (v.empty()) return; size_t want = 0; for (auto & x : v) want += x.iov_len; ssize_t r = syscall(SYS_process_madvise, pfd, v.data(), v.size(), MADV_WILLNEED, 0); if (r != (ssize_t) want) { static int once = printf("process_madvise returned %zd of %zu, errno %d\n", r, want, errno); (void) once; ok = false; } v.clear(); };
    for (uint64_t p : pg) { v.push_back({ base + p*PG, PG }); if (v.size() == 1024) { flush(); if (!ok) return false; } }
    flush(); return ok;
#else
    (void) pg; return false;
#endif
}
static void rd_page(uint64_t p) { char c[64]; if (pread(fdr, c, 64, p*PG) < 0) perror("pread"); }
#endif

static void par(int n, const std::function<void(int)> & f) { std::vector<std::thread> t; for (int i = 1; i < n; i++) t.emplace_back(f, i); f(0); for (auto & x : t) x.join(); }
static void pf_threads(const std::vector<uint64_t> & pg, int n) { std::atomic<size_t> k{0}; par(n, [&](int) { for (size_t i; (i = k.fetch_add(8)) < pg.size();) for (size_t j = i; j < std::min(i + 8, pg.size()); j++) rd_page(pg[j]); }); }
static void probe(int thr, int per) { // what the drive can do: 4 KB random reads past the cache
    std::vector<std::vector<char>> b(thr, std::vector<char>(2*PG)); std::vector<uint64_t> p((size_t) thr*per); for (auto & x : p) x = rnd() % (TBL/PG); std::atomic<int> bad{0}; auto t = clk::now();
    par(thr, [&](int i) { char * q = (char *) (((uintptr_t) b[i].data() + PG - 1)/PG*PG); for (int k = 0; k < per; k++) if (!direct_read(q, p[(size_t) i*per + k])) bad++; });
    const double d = ms(t); printf("DRIVE 4 KB random reads, %2d at a time: %7.0f per second, %5.0f MB/s, %.3f ms each%s\n", thr, thr*per/d*1e3, thr*per*PG/1e3/d, d/per, bad ? " FAILED" : "");
}
static std::vector<uint64_t> pages(const std::vector<uint64_t> & rows, size_t a, size_t b) { std::vector<uint64_t> p; for (size_t i = a; i < b; i++) { p.push_back(rows[i]*ROW/PG); p.push_back((rows[i]*ROW + ROW - 1)/PG); } std::sort(p.begin(), p.end()); p.erase(std::unique(p.begin(), p.end()), p.end()); return p; }

int main(int argc, char ** argv) {
    setvbuf(stdout, NULL, _IONBF, 0); if (argc < 2) return 2;
    const char * f = argv[1]; const int reps = argc > 2 ? atoi(argv[2]) : 3; const bool g = argc > 3 && atoi(argv[3]); const std::string only = argc > 4 ? argv[4] : "";
    if (g) { auto t = clk::now(); if (!gen(f)) { printf("cannot write the file\n"); return 1; } printf("file written: %.0f MB in %.1f s\n", TBL/1e6, ms(t)/1e3); }
    disk_open(f); for (int r = 0; r < 2; r++) { probe(1, 4000); probe(8, 4000); probe(32, 3000); probe(64, 3000); }
    for (int thr : { 1, 4 }) { // the whole table read once in the background
        const char * how = cold(f); auto t = clk::now(); std::atomic<uint64_t> k{0}; const uint64_t B = 8 << 20;
        par(thr, [&](int) { FILE * h = fopen(f, "rb"); setvbuf(h, NULL, _IONBF, 0); std::vector<char> b(B); for (uint64_t o; (o = k.fetch_add(B)) < TBL;) {
#ifdef _WIN32
            _fseeki64(h, o, SEEK_SET);
#else
            fseeko(h, o, SEEK_SET);
#endif
            if (!fread(b.data(), 1, B, h)) printf("read failed\n"); } fclose(h); });
        printf("WHOLE TABLE read once with %d threads: %.1f s, %.0f MB/s (%s)\n", thr, ms(t)/1e3, TBL/1e3/ms(t), how);
    }
    struct A { std::string n; int kind, thr, ahead, adv; }; // kind 0 faults, 1 today, 2 vector, 3 threads
    std::vector<A> arms = { { "faults", 0, 0, 0, 0 }, { "today", 1, 0, 0, 0 }, { "today_normal", 1, 0, 0, 1 }, { "faults_normal", 0, 0, 0, 1 }, { "vector", 2, 0, 0, 0 }, { "threads16", 3, 16, 0, 0 }, { "threads64", 3, 64, 0, 0 },
        { "today_ahead", 1, 0, 1, 0 }, { "vector_ahead", 2, 0, 1, 0 }, { "threads16_ahead", 3, 16, 1, 0 }, { "threads64_ahead", 3, 64, 1, 0 }, { "par2", 4, 2, 0, 0 }, { "par4", 4, 4, 0, 0 }, { "par8", 4, 8, 0, 0 }, { "par16", 4, 16, 0, 0 }, { "par4_ahead", 4, 4, 1, 0 }, { "par8_ahead", 4, 8, 1, 0 }, { "merge64k", 5, 16, 0, 0 }, { "vector_par4", 6, 4, 0, 0 }, { "warm", 0, 0, 0, 0 } };
    if (argc > 5) GROUP = atoi(argv[5]);
    printf("ubatches needed at once: %d\n", GROUP);
    std::map<std::string, std::vector<double>> st, dec, tot;
    for (int r = 0; r < reps; r++) for (size_t ai = 0; ai < arms.size(); ai++) {
        const A & a = arms[(ai + r*5) % arms.size()]; if (!only.empty() && ("," + only + ",").find("," + a.n + ",") == std::string::npos) continue;
        rs = 1234567 + r*7919; std::vector<uint64_t> rows((size_t) UB*NUB*HEADS); // the same rows for every arm of a round
        for (size_t i = 0; i < rows.size(); i++) rows[i] = i > 4096 && rnd() % 100 < 30 ? rows[rnd() % (i/HEADS)*HEADS + i % HEADS] : (i % HEADS)*VOC + rnd() % VOC;
        const char * how = cold(f); map_open(f, a.adv); const size_t per = UB*HEADS;
        if (a.n == "warm") pf_threads(pages(rows, 0, rows.size()), 64);
        std::vector<uint64_t> all = pages(rows, 0, rows.size()); const size_t res0 = resident(all); const dstat s0 = disk_stat();
        double stall = 0, call = 0, first = 0; std::vector<std::thread> bg; auto t0 = clk::now();
        auto fetch = [&](const std::vector<uint64_t> & p) { if (a.kind == 1) pf_today(p); if (a.kind == 2 && !pf_vec(p)) pf_today(p); if (a.kind == 3) pf_threads(p, a.thr);
            if (a.kind == 5) { // join pages that lie less than 64 KB apart, read what is between them too
                std::vector<uint64_t> q; for (uint64_t x : p) { if (!q.empty() && x - q.back() < (uint64_t) a.thr) for (uint64_t y = q.back() + 1; y < x; y++) q.push_back(y); q.push_back(x); } pf_today(q);
            }
            if (a.kind == 6) par(a.thr, [&](int i) { const size_t n = p.size(), T = a.thr; std::vector<uint64_t> q(p.begin() + n*i/T, p.begin() + n*(i + 1)/T); if (!pf_vec(q)) pf_today(q); });
            if (a.kind == 4) par(a.thr, [&](int i) { const size_t n = p.size(), T = a.thr; pf_today(std::vector<uint64_t>(p.begin() + n*i/T, p.begin() + n*(i + 1)/T)); }); };
        if (a.ahead) bg.emplace_back([&] { for (int u = 1; u < NUB; u++) fetch(pages(rows, u*per, (u + 1)*per)); }); // in the order of the ubatches
        for (int g = 0; g < NUB; g += GROUP) {
            auto t = clk::now();
            const bool own_first = a.ahead && !g; // the first ubatch reads its own rows, the thread starts behind it
            if (!a.ahead) { for (int u = g; u < g + GROUP; u++) fetch(pages(rows, u*per, (u + 1)*per)); call += ms(t); } else if (own_first) fetch(pages(rows, 0, per));
            for (int u = g; u < g + GROUP; u++) {
                std::atomic<uint64_t> s{0}; par(GATHER_T, [&](int i) { uint64_t x = 0; char b[72]; for (size_t k = u*per + i; k < (size_t) (u + 1)*per; k += GATHER_T) { memcpy(b, base + rows[k]*ROW, ROW); x += (unsigned char) b[0] + (unsigned char) b[71]; } s += x; }); sum_sink += s;
            }
            const double d = ms(t); stall += d; if (!g) first = d; std::this_thread::sleep_for(std::chrono::duration<double, std::milli>(GPU_MS*GROUP));
        }
        const double total = ms(t0); for (auto & x : bg) x.join(); const dstat s1 = disk_stat(); const double busy = ms(t0);
        // decode: 200 steps of 4 new tokens (one sampled, three drafted), 64 rows each, cold
        double ds = 0; for (int k = 0; k < 200; k++) { std::vector<uint64_t> q(64); for (auto & x : q) x = rnd() % (VOC*HEADS); auto t = clk::now(); if (a.kind) { auto p = pages(q, 0, 64); fetch(p); } uint64_t x = 0; for (uint64_t i : q) x += (unsigned char) base[i*ROW]; sum_sink += x; ds += ms(t); }
        map_close(); st[a.n].push_back(stall); dec[a.n].push_back(ds/200); tot[a.n].push_back(8192e3/total);
        printf("%d %-16s %5.0f tok/s, stall %7.0f ms (first %5.0f, calls %5.0f) of %6.0f ms | decode %6.3f ms per step | read %4.0f MB in %6.0f reads, %5.1f at a time | %zu pages, %zu in memory before | %s\n", r, a.n.c_str(), 8192e3/total, stall, first, call, total, ds/200, s1.mb - s0.mb, s1.n - s0.n, (s1.ms - s0.ms)/std::max(1.0, a.ahead ? busy : stall), all.size(), res0, how);
    }
    for (auto & a : arms) { auto v = st[a.n], d = dec[a.n], q = tot[a.n]; std::sort(q.begin(), q.end()); if (v.empty()) continue; std::sort(v.begin(), v.end()); std::sort(d.begin(), d.end()); printf("MEDIAN %-16s %5.0f tok/s | stall %7.0f ms (%.0f to %.0f) | decode %6.3f ms\n", a.n.c_str(), q[q.size()/2], v[v.size()/2], v.front(), v.back(), d[d.size()/2]); }
    disk_close(); printf("sum %llu\nALL DONE\n", (unsigned long long) sum_sink); return 0;
}
