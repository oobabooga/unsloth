#!/usr/bin/env python3
"""Torch only: 12.3 GB in tensors of LTX-2.5's sizes go card -> RAM -> card the way Module.to does it, with the card's pool filled in between. Every 8 bytes name their cycle, tensor and place, so a wrong word tells where it came from."""
import argparse, collections, json, os, subprocess, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent / "r22s" / "site")); import torch; from r23u_pages import facts
p = argparse.ArgumentParser(); p.add_argument("--mode", default = "move", choices = ["move", "stay"]); p.add_argument("--seconds", type = int, default = 330); p.add_argument("--cycles", type = int, default = 14); p.add_argument("--out", required = True); p.add_argument("--scale", type = float, default = 1); p.add_argument("--low", type = int, default = 4500); p.add_argument("--device", default = "cuda"); p.add_argument("--no-pressure", action = "store_true"); a = p.parse_args()
D = a.device; S = next((f.parent for f in Path("/sys/class/drm").glob("card*/device/mem_info_gtt_total")), None); r = {"args": vars(a), "env": {k: v for k, v in os.environ.items() if k.startswith(("GPU_", "HSA_", "HIP_"))}, "cycles": []}
left = lambda: (int((S / "mem_info_gtt_total").read_text()) - int((S / "mem_info_gtt_used").read_text())) >> 20 if S and D == "cuda" else 200
sync = lambda: torch.cuda.synchronize() if D == "cuda" else None
drop = lambda: torch.cuda.empty_cache() if D == "cuda" else None
def save(): Path(a.out).write_text(json.dumps(r))
TAG = 0x25 << 56
word = lambda c, t: TAG | c << 48 | t << 32
def fill(t, c, i): torch.arange(word(c, i), word(c, i) + t.numel(), out = t)
def who(x): return {"cycle": x >> 48 & 255, "tensor": x >> 32 & 65535, "page": (x & 0xffffffff) >> 9} if (x >> 56) == 0x25 else "zero" if x == 0 else hex(x & (1 << 64) - 1)
def check(t, c, i, step = 1 << 23):
    """Wrong pages of one tensor as runs [first page, pages, what their first word names, wrong words]."""
    out = []; n = 0
    for s in range(0, t.numel(), step):
        q = t[s:s + step]; w = q != torch.arange(word(c, i) + s, word(c, i) + s + q.numel(), device = q.device)
        if not bool(w.any()): continue
        j = w.nonzero().view(-1).cpu(); v = q[w].cpu(); n += len(j)
        for g in torch.unique((j + s) >> 9).tolist():
            k = ((j + s) >> 9) == g; f = who(int(v[k][0])); m = int(k.sum()); same = {"zero"} if f == "zero" else None; h = [g, 1, f, m, int(j[k][0] + s) & 511]
            if out and out[-1][0] + out[-1][1] == g and (f == out[-1][2] or isinstance(f, dict) and isinstance(out[-1][2], dict) and f["tensor"] == out[-1][2]["tensor"] and f["cycle"] == out[-1][2]["cycle"] and f["page"] - out[-1][2]["page"] == out[-1][1]): out[-1][1] += 1; out[-1][3] += m
            else: out.append(h)
            if len(out) > 400: break
    return n, out
MB = 1 << 20; block = [int(37.7 * MB)] * 2 + [int(9.42 * MB)] * 16 + [int(2.36 * MB)] * 12 + [int(.3 * MB)] * 6 + [8192] * 20; sizes = [max(8, int(x * a.scale) // 8) for _ in range(48) for x in block]
class M(torch.nn.Module):
    def __init__(self):
        super().__init__()
        for i, n in enumerate(sizes): self.register_parameter(f"p{i}", torch.nn.Parameter(torch.empty(n, dtype = torch.int64, device = D), requires_grad = False))
m = M(); ps = list(m.parameters()); r["model_mib"] = sum(sizes) * 8 >> 20
def all_bad(c, ts):
    bad = []
    for i, t in enumerate(ts):
        n, runs = check(t, c, i)
        if n: bad.append({"tensor": i, "bytes": t.numel() * 8, "wrong_words": n, "ptr": hex(t.data_ptr()), "runs": runs[:60], "n_runs": len(runs)})
    return bad
# the check itself can fail: 3 pages of tensor 7 overwritten
for i, q in enumerate(ps[:9]): fill(q.data, 1, i)
x = ps[7].data; assert not all_bad(1, [q.data for q in ps[:9]]); x[512:1024] = 0; x[1024:2048] = ps[2].data[:1024]; f = all_bad(1, [q.data for q in ps[:9]]); r["selftest"] = f; assert len(f) == 1 and f[0]["tensor"] == 7 and [q[:2] for q in f[0]["runs"]] == [[1, 1], [2, 2]], f
hog = subprocess.Popen([sys.executable, "-c", """
import sys, threading, time, numpy as np
B = []; run = True
def touch():
    while True:
        for b in list(B): b[::4096] += 1
        time.sleep(1)
threading.Thread(target = touch, daemon = True).start()
for l in sys.stdin:
    n = int(l)
    while len(B) > n: B.pop()
    while len(B) < n: B.append(np.ones(256 << 20, np.uint8))
    print("ok", flush = True)
"""], stdin = subprocess.PIPE, stdout = subprocess.PIPE, text = True)
def hold(n): hog.stdin.write(f"{n}\n"); hog.stdin.flush(); hog.stdout.readline()
def press():
    """The card's pool full, like a decode: twice, so that memory is taken anew."""
    low = 1 << 30
    for _ in range(2):
        B = []
        try:
            while left() > 1600 and len(B) < (400 if D == "cuda" else 1): B.append(torch.full((min(512, left() - 1400) << 20 if D == "cuda" else 1 << 20,), 9, dtype = torch.uint8, device = D)); low = min(low, facts()["MemAvailable"])
        except RuntimeError as e: r.setdefault("press_errors", []).append(str(e)[:120])
        t = time.time()
        while time.time() - t < (4 if D == "cuda" else .1):
            for b in B: b.add_(1)
            sync(); low = min(low, facts()["MemAvailable"])
        mib = sum(b.numel() for b in B) >> 20; B.clear(); drop()
    return mib, low
t0 = time.time(); n = 0
if not a.no_pressure and D == "cuda": n = max(0, (facts()["MemAvailable"] - max(0, left() - 1500) - a.low) // 256)
r["first_hog_mib"] = n * 256; hold(n)
for c in range(2, 2 + a.cycles):
    if time.time() - t0 > a.seconds: break
    way = ("plain", "host_check", "keep")[(c - 2) % 3]; q = {"c": c, "way": way, "hog_mib": n * 256}; f0 = facts(); t = time.time()
    for i, x in enumerate(ps): fill(x.data, c, i)
    sync(); q["at_start"] = all_bad(c, [x.data for x in ps]); kept = None; q["ptr"] = {}
    if a.mode == "move":
        t1 = time.time(); m.to("cpu"); drop(); q["to_host_s"] = round(time.time() - t1, 1); hosts = [hex(x.data_ptr()) for x in ps]
    q["pressed_mib"], q["low_available"] = press() if not a.no_pressure else (0, None)
    if a.mode == "move":
        if way == "host_check": q["host_bad"] = all_bad(c, [x.data for x in ps])
        if way == "keep": kept = [x.data for x in ps]
        t1 = time.time(); m.to(D); sync(); q["to_card_s"] = round(time.time() - t1, 1)
    q["card_bad"] = all_bad(c, [x.data for x in ps]); q["card_bad_again"] = [b["tensor"] for b in all_bad(c, [x.data for x in ps])] if q["card_bad"] else None
    for b in q["card_bad"]:
        if a.mode == "move": b["host_ptr"] = hosts[b["tensor"]]
    if kept: q["host_bad"] = all_bad(c, kept); kept = None
    f1 = facts(); q["delta"] = {k: f1[k] - f0[k] for k in ("pswpin", "pswpout", "evicted_ms", "compact_success")}; q["s"] = round(time.time() - t, 1); r["cycles"].append(q); save()
    print("CYCLE", json.dumps({k: (v if k not in ("card_bad", "host_bad", "at_start") else {"tensors": len(v), "words": sum(b["wrong_words"] for b in v), "first": [(b["tensor"], b["runs"][:3]) for b in v[:3]]}) for k, v in q.items() if k != "ptr"})[:1500], flush = True)
    if not a.no_pressure and D == "cuda" and q["delta"]["pswpout"] < 1 << 20 and q["low_available"] > 2600: n += 6; hold(n)
hog.kill(); r["done"] = True; save()
