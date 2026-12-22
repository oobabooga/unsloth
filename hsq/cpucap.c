// SPDX-License-Identifier: AGPL-3.0-only
// cpucap PID CTLFILE STATFILE: user-space CFS bandwidth stand-in for hosts whose cgroup is read-only. Every 100 ms period the
// process may use quota * 100 ms of CPU (process CPU clock, all threads); then SIGSTOP until the next period, like a throttled
// cgroup. CTLFILE holds the quota in CPUs ("0.5", "max"), re-read every period. Exits when PID is gone (or on SIGTERM, after CONT).
#include <errno.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
static volatile sig_atomic_t quit = 0;
static void on(int s) { (void) s; quit = 1; }
static long long ns(clockid_t c) { struct timespec t; if (clock_gettime(c, &t)) return -1; return t.tv_sec * 1000000000LL + t.tv_nsec; }
static double quota(const char * f) { char b[32] = "max"; FILE * h = fopen(f, "r"); if (h) { if (!fgets(b, sizeof b, h)) strcpy(b, "max"); fclose(h); } return b[0] == 'm' ? 0 : atof(b); }
int main(int c, char ** v) {
    if (c < 4) return 2;
    pid_t p = atoi(v[1]); clockid_t cpu; if (clock_getcpuclockid(p, &cpu)) { perror("cpuclock"); return 1; }
    signal(SIGTERM, on); signal(SIGINT, on);
    const long long P = 100000000LL; long long t = ns(CLOCK_MONOTONIC), stop_ns = 0, periods = 0, thr = 0, debt = 0;
    while (!quit) {
        double q = quota(v[2]); long long u0 = ns(cpu), end = t + P, budget = (long long) (q * P) - debt, stopped = 0;
        if (u0 < 0) break;
        debt = 0; periods++;
        while (!quit) {
            long long now = ns(CLOCK_MONOTONIC); if (now >= end) break;
            if (q > 0) { long long u = ns(cpu) - u0; if (u >= budget) { stopped = now; if (kill(p, SIGSTOP)) goto out; break; } }
            struct timespec s = {0, 500000}; nanosleep(&s, 0);
        }
        long long now = ns(CLOCK_MONOTONIC);
        if (stopped && now < end && !quit) { struct timespec s = {end / 1000000000LL, end % 1000000000LL}; clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &s, 0); }
        if (stopped) { long long over = ns(cpu) - u0 - budget; debt = over > 0 ? over : 0; thr++; stop_ns += ns(CLOCK_MONOTONIC) - stopped; if (kill(p, SIGCONT)) break; }
        t = end; now = ns(CLOCK_MONOTONIC); if (now - t > P) t = now;
        FILE * h = fopen(v[3], "w"); if (h) { fprintf(h, "%lld %lld %lld\n", periods, thr, stop_ns); fclose(h); }
    }
out:
    kill(p, SIGCONT); return 0;
}
