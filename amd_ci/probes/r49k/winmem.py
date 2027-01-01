"""Windows memory readings without extra packages; on another system the psutil part only (dry run)."""
import ctypes, os, re, subprocess, time
MIB = 1 << 20; WIN = os.name == "nt"


def mem():
    """available, total RAM, commit in use, commit limit (MiB)."""
    if not WIN:
        import psutil; v = psutil.virtual_memory(); s = psutil.swap_memory(); return v.available // MIB, v.total // MIB, (v.total - v.available + s.used) // MIB, (v.total + s.total) // MIB
    class P(ctypes.Structure): _fields_ = [("cb", ctypes.c_ulong)] + [(n, ctypes.c_size_t) for n in ("ct", "cl", "cp", "pt", "pa", "sc", "kt", "kp", "kn", "ps")] + [(n, ctypes.c_ulong) for n in ("h", "pr", "th")]
    p = P(); p.cb = ctypes.sizeof(P); ctypes.windll.kernel32.K32GetPerformanceInfo(ctypes.byref(p), p.cb); k = p.ps
    return p.pa * k // MIB, p.pt * k // MIB, p.ct * k // MIB, p.cl * k // MIB


COUNTERS = [r"\GPU Adapter Memory(*)\Shared Usage", r"\GPU Adapter Memory(*)\Dedicated Usage", r"\Memory\Pages Output/sec", r"\Memory\Pages Input/sec", r"\Paging File(_Total)\% Usage", r"\Memory\Modified Page List Bytes"]


class Counters:
    """typeperf in the background, one line per second: (time, {name: value}); GPU rows are summed over the adapters."""
    def __init__(self, path):
        self.path = path; self.p = None
        if WIN: self.f = open(path, "w"); self.p = subprocess.Popen(["typeperf", *COUNTERS, "-si", "1"], stdout = self.f, stderr = subprocess.STDOUT)
    def rows(self):
        if not WIN: return []
        out, head = [], None
        for l in open(self.path, encoding = "utf-8", errors = "replace"):
            c = [x.strip('"') for x in re.findall(r'"[^"]*"', l)]
            if len(c) < 3: continue
            if head is None: head = c; continue
            try: t = time.mktime(time.strptime(c[0].split(".")[0], "%m/%d/%Y %H:%M:%S"))
            except ValueError: continue
            d = {}
            for n, v in zip(head[1:], c[1:]):
                try: k = n.split("\\")[-1]; d[k] = d.get(k, 0.0) + float(v)
                except ValueError: pass
            out.append((t, d))
        return out
    def between(self, a, b):
        q = [d for t, d in self.rows() if a - 1 <= t <= b + 1]; g = [int((d.get("Shared Usage", 0) + d.get("Dedicated Usage", 0)) / MIB) for d in q]
        return {"adapter_max": max(g), "adapter_first": g[0], "adapter_last": g[-1], "pages_out": int(sum(d.get("Pages Output/sec", 0) for d in q)), "pages_in": int(sum(d.get("Pages Input/sec", 0) for d in q)), "pagefile_pct_max": round(max(d.get("% Usage", 0) for d in q), 2), "pagefile_pct_first": round(q[0].get("% Usage", 0), 2)} if g else {}
    def series(self, a, b):
        """(second, MiB on the graphics chip) through one request."""
        return [[round(t - a), int((d.get("Shared Usage", 0) + d.get("Dedicated Usage", 0)) / MIB)] for t, d in self.rows() if a - 1 <= t <= b + 1]
    def stop(self):
        if self.p: self.p.kill(); self.f.close()


def die_with_parent():
    """Ends this process when the one that started it is gone."""
    import threading; ppid = os.getppid()
    def run():
        import psutil
        while psutil.pid_exists(ppid): time.sleep(2)
        os._exit(9)
    threading.Thread(target = run, daemon = True).start()
