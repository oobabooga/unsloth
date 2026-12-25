"""One arm: weights go card -> RAM -> card for --seconds; every byte is compared on the card, and where it is wrong the RAM copy too (right there: the way back broke it)."""
import argparse, ctypes, glob, json, os, resource, sys, time
p = argparse.ArgumentParser(); p.add_argument("--arm"); p.add_argument("--seconds", type = float); p.add_argument("--out"); p.add_argument("--speed", action = "store_true"); a = p.parse_args()
import torch
DRY = os.environ.get("R22S_DRY"); DEV = "cpu" if DRY else "cuda"; MIB = 1 << 20; torch.set_num_threads(2 if DRY else 8); r = {"arm": a.arm, "env": os.environ.get("GPU_PINNED_MIN_XFER_SIZE"), "rounds": []}
sync = (lambda: None) if DRY else torch.cuda.synchronize; clear = (lambda: None) if DRY else torch.cuda.empty_cache
def save(): open(a.out, "w").write(json.dumps(r))
def vm():
    q = {l.split()[0]: int(l.split()[1]) for l in open("/proc/vmstat") if l.startswith(("pswpin", "pswpout", "pgmigrate_success", "compact_success", "pgscan_kswapd ", "pgscan_direct "))}
    try: q["evicted_ms"] = sum(int(open(f).read()) for f in glob.glob(f"/sys/class/kfd/kfd/proc/{os.getpid()}/stats_*/evicted_ms"))
    except Exception: q["evicted_ms"] = -1
    q["majflt"] = resource.getrusage(resource.RUSAGE_SELF).ru_majflt; return q
avail = lambda: next(int(l.split()[1]) >> 10 for l in open("/proc/meminfo") if l.startswith("MemAvailable"))
def gen(i, n): return torch.randint(0, 256, (n,), dtype = torch.uint8, device = DEV, generator = torch.Generator(device = DEV).manual_seed(1000 + i))
buf = torch.empty(64 * MIB, dtype = torch.uint8, pin_memory = not DRY)
def bounced(s, d):
    for o in range(0, s.numel(), buf.numel()):
        k = min(buf.numel(), s.numel() - o); buf[:k].copy_(s[o:o + k]); d[o:o + k].copy_(buf[:k])
    return d
def down(s):
    if a.arm == "buffer": return bounced(s, torch.empty_like(s, device = "cpu"))
    if a.arm == "pinned": return torch.empty(s.numel(), dtype = s.dtype, pin_memory = not DRY).copy_(s)
    return s.to("cpu", copy = True)
def up(h): return bounced(h, torch.empty_like(h, device = DEV)) if a.arm == "buffer" else h.to(DEV, copy = True)
if a.speed:   # no shortage: what the setting costs
    n = 40 if DRY else 4096; h = torch.randint(0, 256, (n * MIB,), dtype = torch.uint8); f = a.out + ".bin"; h.numpy().tofile(f); S = {}
    for q in range(5):
        for name, src in (("pageable 4 GB to card", lambda: [h]), ("pageable in 2 MB pieces to card", lambda: h.split(2 * MIB)), ("file pages in 32 MB pieces to card", lambda: torch.from_file(f, shared = False, size = n * MIB, dtype = torch.uint8).split(32 * MIB))):
            z = src(); sync(); t = time.time(); y = [w.to(DEV) for w in z]; sync(); S.setdefault(name, []).append(round(n / 1024 / (time.time() - t), 2)); del y, z
        c = h.to(DEV); sync(); t = time.time(); y = c.to("cpu"); S.setdefault("card to pageable 4 GB", []).append(round(n / 1024 / (time.time() - t), 2)); del c, y
    os.unlink(f); r["gb_per_s"] = S; save(); sys.exit(0)
if a.arm == "locked":
    lim = resource.getrlimit(resource.RLIMIT_MEMLOCK); resource.setrlimit(resource.RLIMIT_MEMLOCK, (lim[1], lim[1])); r["memlock"] = lim
sizes = [(37 * MIB) + 512 * (i % 7) for i in range(3 if DRY else 160)] + [MIB + 64 * (i % 5) + 262144 * (i % 11) for i in range(8 if DRY else 2700)]; r["mib"] = sum(sizes) >> 20; T0 = time.time(); n = 0
while time.time() - T0 < a.seconds:
    C = [gen(i, k) for i, k in enumerate(sizes)]; sync(); v = vm(); lo = avail(); t = time.time(); H = [None] * len(C)
    for i in range(len(C)): H[i] = down(C[i]); C[i] = None
    if a.arm == "locked":   # stays out of swap; the kernel may still move pages
        bad_lock = sum(ctypes.CDLL(None, use_errno = True).mlock(ctypes.c_void_p(h.data_ptr()), ctypes.c_size_t(h.numel())) != 0 for h in H)
    x = {"n": n, "down_s": round(time.time() - t, 2)}; clear(); lo = min(lo, avail())
    fill = [torch.full((MIB if DRY else 1024 * MIB,), 3, dtype = torch.uint8, device = DEV) for _ in range(16)]; sync(); time.sleep(0.5); lo = min(lo, avail()); del fill; clear()
    if a.arm == "fault": H[1][8192:12288] = 0
    t = time.time(); C = [up(h) for h in H]; sync(); x["up_s"] = round(time.time() - t, 2); w = vm(); x["delta"] = {k: w[k] - v[k] for k in v}; x["low"] = lo; x["bad"] = []
    if a.arm == "locked": x["lock_failed"] = bad_lock; [ctypes.CDLL(None).munlock(ctypes.c_void_p(h.data_ptr()), ctypes.c_size_t(h.numel())) for h in H]
    for i, c in enumerate(C):
        e = gen(i, c.numel()); m = c != e
        if m.any():
            eh = bounced(e, torch.empty(e.numel(), dtype = torch.uint8)); hm = H[i] != eh; d = m.nonzero().view(-1).cpu(); at = H[i].data_ptr() % 4096; g = torch.unique((d + at) // 4096); hd = hm.nonzero().view(-1)
            hits = []
            if len(x["bad"]) < 3:
                s = c[int(d[0]):int(d[0]) + 8].clone()
                for j, k in enumerate(sizes):
                    z = gen(j, k); q = z[:-7] == s[0]
                    for b in range(1, 8): q &= z[b:k - 7 + b] == s[b]
                    hits += [[j, int(o)] for o in q.nonzero().view(-1)[:2]]
            x["bad"].append({"tensor": i, "size": sizes[i], "bytes": len(d), "first": int(d[0]), "last": int(d[-1]), "host_at": at, "pages": len(g), "whole_pages": bool((int(d[0]) + at) % 4096 < 16 and (int(d[-1]) + 1 + at) % 4096 in (0, *range(4080, 4096))), "ram_wrong_bytes": int(hd.numel()), "ram_same_wrong": bool(torch.equal(H[i][d], c.cpu()[d])), "zeros": round(float((c[d.to(DEV)] == 0).float().mean()), 3), "bytes_of": hits})
        C[i] = None
    del H; r["rounds"].append(x); n += 1; print(a.arm, json.dumps(x)[:900], flush = True); save()
