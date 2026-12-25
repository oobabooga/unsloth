"""Do copies between the GPU and ordinary memory stay right when the kernel moves or swaps the pages? PyTorch only, no memory shortage.
Each step keeps the content (pageout: to swap; collapse: small pages moved into a huge one; compact: all of memory, needs root) or replaces the memory and writes it anew (remap).
before = copy, step, copy again, write new data, copy again; during = the step runs in a thread while the copies run. Every copy is checked at once, on a path that uses a pinned buffer.
Control: the same step without any copy must not change a byte."""
import argparse, ctypes, json, os, subprocess, threading, time
import torch
p = argparse.ArgumentParser(); p.add_argument("--seconds", type = float, default = 3); p.add_argument("--out"); p.add_argument("--copy", default = "plain"); a = p.parse_args(); DRY = os.environ.get("R22S_DRY"); DEV = "cpu" if DRY else "cuda"
C = ctypes.CDLL(None, use_errno = True); C.mmap.restype = ctypes.c_void_p; C.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]; C.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]; C.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
HUGE, PAGE = 2 << 20, 4096; torch.set_num_threads(4); g = torch.Generator().manual_seed(1); trusted = torch.empty(16 << 20, dtype = torch.uint8, pin_memory = not DRY); stage = torch.empty(8 << 20, dtype = torch.uint8, pin_memory = not DRY)
def root(cmd): return subprocess.run(["sudo", "-n", "sh", "-c", cmd], capture_output = True).returncode == 0
try: ROOT = not DRY and root("true")
except OSError: ROOT = False
def new(n): return torch.randint(0, 256, (n,), dtype = torch.uint8, generator = g)
def to_gpu(x): q = trusted[:x.numel()]; q.copy_(x); return q.to(DEV, copy = True)
def to_ram(x): q = trusted[:x.numel()]; q.copy_(x); return q.clone()
def cp(d, s):
    if a.copy != "buffer": d.copy_(s); return
    for o in range(0, s.numel(), stage.numel()): k = min(stage.numel(), s.numel() - o); stage[:k].copy_(s[o:o + k]); d[o:o + k].copy_(stage[:k])
class Buf:
    def __init__(self, n):
        self.n = n; self.len = (n + HUGE - 1) // HUGE * HUGE; self.raw = C.mmap(None, self.len + HUGE, 3, 0x22, -1, 0); self.at = (self.raw + HUGE - 1) // HUGE * HUGE; C.madvise(self.at, self.len, 15); self.view()   # NOHUGEPAGE
    def view(self): self.t = torch.frombuffer((ctypes.c_ubyte * self.n).from_address(self.at), dtype = torch.uint8)
    def step(self, how):
        if how == "pageout": return C.madvise(self.at, self.len, 21)
        if how == "collapse": C.madvise(self.at, self.len, 14); return C.madvise(self.at, self.len, 25)
        if how == "compact": return 0 if root("echo 1 > /proc/sys/vm/compact_memory") else -1
        if how == "remap": C.mmap(self.at, self.len, 3, 0x32, -1, 0); return C.madvise(self.at, self.len, 15)
        return 0
    def close(self): del self.t; C.munmap(self.raw, self.len + HUGE)
vm = lambda: {l.split()[0]: int(l.split()[1]) for l in open("/proc/vmstat") if l.startswith(("pswpout", "pgmigrate_success", "thp_collapse_alloc ", "compact_success"))}
R = []; r = {"copy": a.copy, "env": {k: v for k, v in os.environ.items() if k.startswith(("GPU_PINNED", "HSA_USERPTR"))}, "root": ROOT, "modes": R}
for mib in (0.9, 1.1, 2, 16):
    n = int(mib * (1 << 20)) // 64 * 64
    for how in ("none", "pageout", "collapse", "remap") + (("compact",) if ROOT else ()):
        for when in ("before",) if how in ("none", "remap") else ("before", "during"):
            x = {"mib": mib, "step": how, "when": when, "control": 0, "control_changed": 0, "up": 0, "up_wrong": 0, "down": 0, "down_wrong": 0, "step_failed": 0, "examples": []}; v = vm(); t0 = time.time(); keep = []; B = [Buf(n) for _ in range(8)]
            src = [new(n) for _ in range(3)]; card = [to_gpu(s) for s in src]
            def check(way, got, want, old, at):
                x[way] += 1; bad = (got != (to_gpu(want) if way == "up" else want))
                if bad.any():
                    x[way + "_wrong"] += 1; bad = bad.cpu(); q = torch.unique((bad.nonzero().view(-1) + at % PAGE) // PAGE); c = to_ram(got) if way == "up" else got
                    if len(x["examples"]) < 5: x["examples"].append({"way": way, "after": label, "wrong_pages": int(q.numel()), "which": q[:10].tolist(), "bytes": int(bad.sum()), "is_data_before": round(float((c == old)[bad].float().mean()), 3), "zeros": round(float((c[bad] == 0).float().mean()), 3)})
            i = 0
            while time.time() - t0 < a.seconds or i < 8:
                if how == "collapse" and len(keep) * B[0].len < (2 << 30): keep.append(B[i % 8]); B[i % 8] = Buf(n)   # a new place each time: collapsed memory stays collapsed
                b = B[i % 8]; w, w2, w3 = src; c, c2, c3 = card; stop = None
                b.t.copy_(w); x["step_failed"] += b.step(how) != 0 if how != "remap" else 0; x["control"] += 1; x["control_changed"] += not torch.equal(b.t, w)
                if how == "collapse": keep.append(b); b = B[i % 8] = Buf(n); b.t.copy_(w)
                if when == "during":
                    stop = threading.Event()
                    def loop(z = b):
                        while not stop.is_set(): z.step(how); time.sleep(0.0002)
                    th = threading.Thread(target = loop); th.start()
                d = torch.empty(n, dtype = torch.uint8, device = DEV)
                label = "first copy"; cp(d, b.t); check("up", d, w, w3, b.at)
                if when == "before": b.step(how)
                if how == "remap": b.t.copy_(w)
                label = "step"; d.zero_(); cp(d, b.t); check("up", d, w, w3, b.at)
                b.t.copy_(w2); label = "step, new data"; cp(d, b.t); check("up", d, w2, w, b.at)
                if when == "before": b.step(how)
                if how == "remap": b.t.fill_(1)
                label = "step"; cp(b.t, c3); check("down", b.t, w3, w2, b.at)
                cp(b.t, c); label = "copy over it"; check("down", b.t, w, w3, b.at)
                if stop: stop.set(); th.join()
                if when == "during": check("down", b.t, w, w3, b.at)   # still right when the pages come back
                i += 1
            for b in B + keep: b.close()
            u = vm(); x["vmstat"] = {k: u[k] - v[k] for k in v}; R.append(x); print(json.dumps({k: q for k, q in x.items() if k != "examples"}), json.dumps(x["examples"][:2])[:700] if x["examples"] else "", flush = True)
            if a.out: open(a.out, "w").write(json.dumps(r))
