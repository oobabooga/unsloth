"""Scratch (spill) bytes per lane of every compiled kernel in the Triton caches, read from the code object's own notes. argv: OUT [CACHE_DIR ..]"""
import glob, json, os, re, sys
def num(b, i):   # msgpack integer at i
    t = b[i]
    if t < 0x80: return t
    n = {0xcc: 1, 0xcd: 2, 0xce: 4, 0xcf: 8}.get(t); return int.from_bytes(b[i + 1:i + 1 + n], "big") if n else None
def text(b, i):
    t = b[i]
    if 0xa0 <= t <= 0xbf: n, i = t & 31, i + 1
    elif t == 0xd9: n, i = b[i + 1], i + 2
    elif t == 0xda: n, i = int.from_bytes(b[i + 1:i + 3], "big"), i + 3
    else: return "?"
    return b[i:i + n].decode(errors = "replace")
dirs = sys.argv[2:] or [os.path.expanduser("~/.triton/cache"), os.path.join(os.environ.get("XDG_CACHE_HOME", os.path.expanduser("~/.cache")))] + glob.glob("/tmp/torchinductor_*") + glob.glob(os.path.join(os.environ.get("TMPDIR", "/tmp"), "torchinductor_*")); seen, rows = set(), []
for d in dirs:
    for p in glob.glob(d + "/**/*.hsaco", recursive = True):
        b = open(p, "rb").read(); h = hash(b)
        if h in seen: continue
        seen.add(h); f = lambda k: [num(b, m.end()) for m in re.finditer(re.escape(k), b)]; name = [text(b, m.end()) for m in re.finditer(rb"\.symbol(?=[\xa0-\xbf\xd9\xda])", b)]
        rows.append({"kernel": (name or [os.path.basename(p)])[0], "scratch_bytes": max(f(b".private_segment_fixed_size") or [-1]), "vgpr": max(f(b".vgpr_count") or [-1]), "vgpr_spill": max(f(b".vgpr_spill_count") or [-1]), "sgpr_spill": max(f(b".sgpr_spill_count") or [-1]), "group": max(f(b".group_segment_fixed_size") or [-1])})
rows.sort(key = lambda r: -r["scratch_bytes"]); json.dump({"ok": True, "dirs": dirs, "kernels": rows}, open(sys.argv[1], "w"), indent = 1); print("SCRATCH kernels", len(rows), "with scratch", sum(r["scratch_bytes"] > 0 for r in rows), flush = True)
for r in rows[:40]: print("SCRATCH", r, flush = True)
