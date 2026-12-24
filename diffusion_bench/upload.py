"""Weights of one model from the file cache to the card in a new process, the way Studio's upload does it and variations. usage: upload.py VARIANT FILE..."""
import json, os, struct, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
import torch
v, files = sys.argv[1], sys.argv[2:]; o = dict(x.split("=") for x in v.split(",") if "=" in x); th, buf, chunk = int(o.get("t", 8)), int(o.get("b", 16)), int(o.get("c", 16)) << 20
T = time.perf_counter; t0 = T(); torch.zeros(1, device="cuda"); torch.cuda.synchronize(); init = T() - t0
if "warmfirst" in v or "warmpar" in v:
    def warm():
        with torch.no_grad(): torch.nn.functional.conv2d(torch.randn(1, 16, 64, 64, device="cuda", dtype=torch.bfloat16), torch.randn(128, 16, 3, 3, device="cuda", dtype=torch.bfloat16), padding=1); torch.cuda.synchronize()
    w = threading.Thread(target=warm); t0 = T(); w.start()
    if "warmfirst" in v: w.join()
    warm_s = T() - t0
ts = []
for f in files:
    with open(f, "rb") as h: n = struct.unpack("<Q", h.read(8))[0]; j = json.loads(h.read(n))
    ts += [(f, 8 + n + x["data_offsets"][0], x["data_offsets"][1] - x["data_offsets"][0]) for k, x in j.items() if k != "__metadata__" and x["data_offsets"][1] - x["data_offsets"][0] >= 1 << 20]
tot = sum(t[2] for t in ts); local = threading.local(); R = {"variant": v, "gib": round(tot / 2**30, 2), "tensors": len(ts), "init_s": round(init, 2)}
def fill(view, f, off, size):
    d = local.__dict__.setdefault("fh", {})
    if f not in d: d[f] = open(f, "rb", buffering=0)
    d[f].seek(off); got = 0
    while got < size: got += d[f].readinto(view[got:size])
t0 = T(); pins = [torch.empty(chunk, dtype=torch.uint8, pin_memory="nopin" not in v) for _ in range(buf)]; views = [memoryview(p.numpy()) for p in pins]; R["pin_s"] = round(T() - t0, 2)
jobs = [(i, f, off + a, a, min(chunk, n - a)) for i, (f, off, n) in enumerate(ts) for a in range(0, n, chunk)]
if "readonly" in v:
    t0 = T()
    with ThreadPoolExecutor(th) as p:
        q = [p.submit(fill, views[k % buf], j[1], j[2], j[4]) for k, j in enumerate(jobs)]; [x.result() for x in q]
    R["read_s"] = round(T() - t0, 2)
else:
    t0 = T(); dst = [torch.empty(n, dtype=torch.uint8, device="cuda") for _, _, n in ts]; torch.cuda.synchronize(); R["alloc_s"] = round(T() - t0, 2)
    if "touch" in v: t0 = T(); [x.zero_() for x in dst]; torch.cuda.synchronize(); R["touch_s"] = round(T() - t0, 2)
    t0 = T(); s = torch.cuda.Stream(); ev = [None] * buf; wait = [0.0, 0.0]
    def job(k):
        j = jobs[k]; b = k % buf; a = T(); ev[b] is not None and ev[b].synchronize(); c = T(); fill(views[b], j[1], j[2], j[4]); return c - a, T() - c
    with ThreadPoolExecutor(th) as p, torch.cuda.stream(s):
        pend = {k: p.submit(job, k) for k in range(min(buf, len(jobs)))}; main_wait = 0
        for k, (i, f, off, a, n) in enumerate(jobs):
            c = T(); x = pend.pop(k).result(); main_wait += T() - c; wait[0] += x[0]; wait[1] += x[1]
            dst[i][a:a + n].copy_(pins[k % buf][:n], non_blocking=True); e = torch.cuda.Event(); e.record(s); ev[k % buf] = e
            if k + buf < len(jobs): pend[k + buf] = p.submit(job, k + buf)
        s.synchronize()
    R.update(ring_s=round(T() - t0, 2), wait_for_read_s=round(main_wait, 2), threads_event_wait_s=round(wait[0], 1), threads_read_s=round(wait[1], 1))
if "warm" in v: w.join(); R["warm_s"] = round(T() - t0 if "warmpar" in v else warm_s, 2)
print("UPLOAD " + json.dumps(R), flush=True)
