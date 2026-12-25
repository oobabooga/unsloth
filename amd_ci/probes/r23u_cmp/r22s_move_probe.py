#!/usr/bin/env python3
"""Does a model that goes to RAM and back (module.to, what Studio's decode recovery does) keep its bytes when the PC swaps? 12.3 GB of random weights, regenerated on the card for the
comparison. Rounds: calm = no pressure; plain = module.to under swap; check = the same with sums per 4 KiB page taken in RAM (says which way damages); staged = through one pinned buffer;
fault = calm with one page changed on purpose (the comparison must see it); down = only the way to RAM is plain, up = only the way back is plain. "xN" = N shuffled cycles of plain,staged,down,up."""
import argparse, ctypes, json, os, subprocess, sys, threading, time
from pathlib import Path
p = argparse.ArgumentParser(); p.add_argument("--state", default = "head"); p.add_argument("--checkout"); p.add_argument("--out", default = "out/obs_head.json"); p.add_argument("--rounds", default = "calm,plain,staged,plain,check,staged,plain,check,plain,staged,plain,check,staged,plain,check,plain,staged,fault")
a, _ = p.parse_known_args(); out = Path(a.out).resolve(); out.parent.mkdir(parents = True, exist_ok = True); T0 = time.time(); r = {"state": a.state, "rounds": []}; save = lambda: out.write_text(json.dumps(r, indent = 1))
HERE = Path(__file__).resolve().parent / "r22s_move"; DRY = os.environ.get("R22S_DRY"); LIM = 50; MIB = 1 << 20
if a.state != "head": save(); sys.exit(0)
import torch
DEV = "cpu" if DRY else "cuda"; bal = None; torch.set_num_threads(2 if DRY else 8)
mem = lambda: {l.split(":")[0]: int(l.split()[1]) >> 10 for l in open("/proc/meminfo") if l.split()[1].isdigit()}
vm = lambda: {l.split()[0]: int(l.split()[1]) for l in open("/proc/vmstat") if l.startswith(("pswpin", "pswpout", "allocstall", "compact_stall", "compact_fail", "pgscan_direct ", "pgscan_kswapd ", "pgsteal_anon", "pgsteal_file"))}
low = {"available": 1 << 30, "free": 1 << 30}; on = [True]
def watch():
    while on[0]:
        m = mem(); low["available"] = min(low["available"], m["MemAvailable"]); low["free"] = min(low["free"], m["MemFree"]); time.sleep(0.1)
def gen(i, n): return torch.randint(0, 256, (n,), dtype = torch.uint8, device = DEV, generator = torch.Generator(device = DEV).manual_seed(1000 + i))
def pages(x): return x[:x.numel() // 4096 * 4096].view(-1, 4096).sum(1, dtype = torch.int64)
def where(g, sizes):
    hits = []
    for i, n in enumerate(sizes):   # whose bytes are these
        e = gen(i, n); m = e[:-7] == g[0]
        for z in range(1, 8): m &= e[z:e.numel() - 7 + z] == g[z]
        hits += [[i, int(o)] for o in m.nonzero().view(-1)[:3]]
        if len(hits) > 5: break
    return hits
def move(m, to, buf):
    if buf is None: m.to(to); return
    n = buf.numel()
    for q in m.parameters():   # one pinned buffer, the driver never sees the pageable side
        s = q.data; d = torch.empty_like(s, device = to)
        for o in range(0, s.numel(), n):
            k = min(n, s.numel() - o); buf[:k].copy_(s[o:o + k]); d[o:o + k].copy_(buf[:k])
        q.data = d
try:
    if not DRY:
        bs = out.with_name("ballast.jsonl"); bal = subprocess.Popen([sys.executable, str(HERE / "gpu_ballast.py"), "--left", "29148", "--state", str(bs)], stdout = subprocess.PIPE, text = True)
        if bal.stdout.readline().strip() != "READY": raise RuntimeError("no ballast")
    sizes = [(37 << 20) + 512 * (i % 7) for i in range(6 if DRY else 325)] + [(4096 << (i % 9)) + 64 * (i % 5) for i in range(20 if DRY else 1200)]
    M = torch.nn.Module(); [M.register_parameter(f"p{i}", torch.nn.Parameter(gen(i, n), requires_grad = False)) for i, n in enumerate(sizes)]
    ref = [pages(q.data).cpu() for q in M.parameters()]; r["mib"] = sum(sizes) >> 20; r["torch"] = torch.__version__; r["kernel"] = os.uname().release; r["start"] = mem()
    for f in ("/sys/module/ttm/parameters/pages_limit", "/proc/sys/vm/swappiness", "/sys/kernel/mm/transparent_hugepage/enabled", "/sys/kernel/mm/lru_gen/enabled"):
        try: r[f] = open(f).read().strip()
        except OSError as e: r[f] = repr(e)
    buf = torch.empty(64 * MIB, dtype = torch.uint8, pin_memory = not DRY); threading.Thread(target = watch, daemon = True).start(); hog = None
    def touch():
        while on[0]:
            h = hog
            if h is None: time.sleep(0.2); continue
            for o in range(0, h.numel(), 256 * MIB):
                h[o:o + 256 * MIB:4096] += 1; time.sleep(0.02)
    threading.Thread(target = touch, daemon = True).start()
    import random
    ARMS = []; rnd = random.Random(7)
    for q in a.rounds.split(","):
        if q[0] == "x": ARMS += [w for _ in range(int(q[1:])) for w in rnd.sample(["plain", "staged", "down", "up"], 4)]
        else: ARMS.append(q)
    for k, arm in enumerate(ARMS):
        if (time.time() - T0) / 60 > LIM and arm != "fault": continue
        press = arm in ("plain", "check", "staged", "up", "down", "locked", "checked") and not DRY
        if press and k % 8 == 1: hog = None; time.sleep(0.5)   # fresh memory of other programs
        if press and hog is None:   # hot memory of other programs: 19 GB stay available with the model on the card
            hog = torch.ones(max(0, mem()["MemAvailable"] - 19000) * MIB, dtype = torch.uint8); time.sleep(2)
        if not press: hog = None
        x = {"n": k, "arm": arm, "hog_mib": hog.numel() >> 20 if hog is not None else 0, "before": mem()["MemAvailable"]}; low.update(available = 1 << 30, free = 1 << 30); v = vm(); t = time.time(); b = buf if arm in ("staged", "up") else None; b2 = buf if arm in ("staged", "down") else None
        if arm == "checked":
            if DRY: os.environ["UNSLOTH_CHECK_MOVED_WEIGHTS"] = "1"
            sys.path.insert(0, str(Path(a.checkout).resolve() / "studio/backend"))
            from core.inference import diffusion_checked_move as CM, diffusion_vae_oom as VO
            assert DRY or CM.wanted(torch.device("cuda", 0)); again = [0, 0]; way = [0]; keep = CM._copy_again
            def counted(q, d): again[way[0]] += 1; return keep(q, d)
            CM._copy_again = counted; VO._to_host(M)
        elif arm == "locked":   # ordinary memory that the kernel may not swap (it may still move pages)
            import resource; lim = resource.getrlimit(resource.RLIMIT_MEMLOCK)[1]; resource.setrlimit(resource.RLIMIT_MEMLOCK, (lim, lim)); C = ctypes.CDLL(None, use_errno = True); x["lock_failed"] = 0
            for q in M.parameters(): h = torch.empty(q.numel(), dtype = q.dtype); x["lock_failed"] += C.mlock(ctypes.c_void_p(h.data_ptr()), ctypes.c_size_t(h.numel())) != 0; h.copy_(q.data); q.data = h
        else: move(M, "cpu", b)
        x["to_ram_s"] = round(time.time() - t, 2); v1 = vm(); x["to_ram_swapout_mib"] = (v1["pswpout"] - v["pswpout"]) >> 8
        ptr = [q.data_ptr() for q in M.parameters()]
        if DEV == "cuda": torch.cuda.empty_cache()
        if arm == "fault": M.p1.data[8192:12288] = 0
        fill = [torch.full((1024 * MIB,), 3, dtype = torch.uint8, device = DEV) for _ in range(16)] if press else []   # the decode
        if fill: torch.cuda.synchronize(); time.sleep(1)
        if arm == "check": x["wrong_in_ram"] = [[i, w[:20], len(w)] for i, q in enumerate(M.parameters()) if (w := (pages(q.data) != ref[i]).nonzero().view(-1).tolist())]
        del fill
        if DEV == "cuda": torch.cuda.empty_cache()
        t = time.time()
        if arm == "checked": way[0] = 1; VO._return_to(M, torch.device("cuda", 0) if not DRY else torch.device("cpu")); x["copied_again"] = again
        else: move(M, DEV, b2)
        if DEV == "cuda": torch.cuda.synchronize()
        x["to_card_s"] = round(time.time() - t, 2); v2 = vm(); x["vmstat"] = {q: v2[q] - v[q] for q in v}; x["swapout_mib"] = (v2["pswpout"] - v["pswpout"]) >> 8; x["swapin_mib"] = (v2["pswpin"] - v["pswpin"]) >> 8; x["low"] = dict(low); bad = []
        for i, q in enumerate(M.parameters()):
            e = gen(i, q.numel()); d = (q.data != e).nonzero().view(-1)
            if d.numel():
                o = int(d[0]); g = d // 4096; u = torch.unique(g); y = q.data[u[0] * 4096:u[0] * 4096 + 4096]
                bad.append({"tensor": i, "size": q.numel(), "bytes": int(d.numel()), "first": o, "last": int(d[-1]), "pages": int(u.numel()), "page_list": u[:24].tolist(), "host_offset_in_page": ptr[i] % 4096, "zeros": float((q.data[d] == 0).float().mean()), "got": q.data[o:o + 16].tolist(), "want": e[o:o + 16].tolist(), "constant_page": bool((y == y[0]).all()), "found_at": where(q.data[o:o + 8].clone(), sizes) if len(bad) < 4 else None}); q.data.copy_(e)
        x["bad"] = bad; r["rounds"].append(x); print("ROUND", json.dumps(x)[:700 if not bad else 3000], flush = True); save()
except Exception as e: r["error"] = repr(e)[:800]
finally:
    on[0] = False
    if bal: r["ballast"] = [json.loads(l) for l in bs.read_text().splitlines()] if bs.exists() else []; bal.kill(); bal.wait()
r["min"] = round((time.time() - T0) / 60, 1); save(); print("DONE", r["min"], "min", r.get("error"), flush = True)
