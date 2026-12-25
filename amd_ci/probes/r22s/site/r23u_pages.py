"""Which bytes changed: one fingerprint per 4 KiB page of every tensor, taken on the card, a copy of the good bytes on disk (dropped from the page cache at once), and for wrong pages where, how many and what is there now."""
import json, os
import torch
P = 4096
_W = {}
def flat(t):
    t = t.detach().as_subclass(torch.Tensor); return (t if t.is_contiguous() else t.contiguous()).reshape(-1).view(torch.uint8)
def coef(dev):
    if dev not in _W:
        g = torch.Generator().manual_seed(23); _W[dev] = torch.randint(1, 1 << 40, (P // 4,), generator = g, dtype = torch.int64).mul_(2).add_(1).to(dev)
    return _W[dev]
def prints(t):
    """int64 per page (the last one filled up with zeros), on the CPU."""
    b = flat(t); c = coef(b.device); out = []; step = P * 4096
    for i in range(0, b.numel(), step):
        q = b[i:i + step]; r = q.numel() % P
        if r: q = torch.cat([q, q.new_zeros(P - r)])
        if q.storage_offset() % 4: q = q.clone()
        out.append((q.view(torch.int32).view(-1, P // 4).to(torch.int64) * c).sum(1))
    return torch.cat(out).cpu() if out else torch.zeros(0, dtype = torch.int64)
def named(m):
    seen = set()
    for n, t in [*m.named_parameters(), *m.named_buffers()]:
        if id(t) not in seen and t.numel(): seen.add(id(t)); yield n, t
def baseline(m, path):
    good, off = {}, 0
    with open(path, "wb") as f:
        for n, t in named(m):
            b = flat(t).cpu().numpy(); good[n] = (prints(t), off, b.size); f.write(b.tobytes()); off += b.size
            if off % (1 << 28) < b.size: f.flush(); os.fsync(f.fileno()); os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        f.flush(); os.fsync(f.fileno()); os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    return good
def runs(idx):
    out = []
    for i in idx:
        if out and i == out[-1][0] + out[-1][1]: out[-1][1] += 1
        else: out.append([i, 1])
    return out
def compare(m, good, path, where = None, keep = 6):
    """Every tensor whose pages differ: page runs, address of the first one, what the page holds now (zeros, another page of the model, else its first words) beside the good bytes."""
    index = None; bad = []; zero = int(prints(torch.zeros(P, dtype = torch.uint8))[0])
    for n, t in named(m):
        now = prints(t); g, off, size = good[n]; d = (now != g).nonzero().view(-1).tolist()
        if not d: continue
        if index is None:
            index = {}
            for k, (h, _, _) in good.items():
                for i, x in enumerate(h.tolist()): index.setdefault(x, (k, i))
        b = flat(t); r = {"tensor": n, "bytes": size, "pages": len(d), "of": len(g), "runs": runs(d)[:40], "ptr": hex(b.data_ptr()), "host_ptr": (where or {}).get(n), "holds": {}, "show": []}
        for i in d:
            x = int(now[i]); k = "zeros" if x == zero else "page of " + index[x][0] + f" ({index[x][1] - i:+d})" if x in index else "other"; r["holds"][k] = r["holds"].get(k, 0) + 1
        with open(path, "rb") as f:
            for i in d[:keep]:
                a = b[i * P:(i + 1) * P].cpu().numpy(); f.seek(off + i * P); o = f.read(len(a)); w = [j for j in range(len(a)) if a[j] != o[j]]
                r["show"].append({"page": i, "wrong_bytes": len(w), "first": w[:1], "last": w[-1:], "lines64": len({j // 64 for j in w}), "now": bytes(a[:32]).hex(), "good": o[:32].hex()})
        bad.append(r)
    return bad
def facts():
    """Swap counters, memory, and how long the kernel kept the GPU queues of any process stopped (evicted_ms)."""
    import glob
    q = {l.split()[0]: int(l.split()[1]) for l in open("/proc/vmstat") if l.startswith(("pswpin", "pswpout", "compact_success"))}
    q.update({l.split(":")[0]: int(l.split()[1]) >> 10 for l in open("/proc/meminfo") if l.startswith(("MemAvailable", "MemFree", "SwapFree"))})
    e = 0
    for f in glob.glob("/sys/class/kfd/kfd/proc/*/stats_*/evicted_ms"):
        try: e += int(open(f).read())
        except (OSError, ValueError): pass
    q["evicted_ms"] = e; return q
