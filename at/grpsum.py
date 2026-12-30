# SPDX-License-Identifier: AGPL-3.0-only
import glob, os, re, sys
d = {}; K = {}
for p in glob.glob(sys.argv[1] + "/grp_*_*_*.txt"):
    f, kv, sc = re.match(r"grp_(\w+?)_(\d+)_([\d.]+)\.txt", os.path.basename(p)).groups(); last = None; e = None
    for l in open(p, encoding="utf-8", errors="replace"):
        m = re.search(r"AT_KERNEL (\w+) ", l); K.setdefault(f, {}); 
        if m: K[f][m.group(1)] = K[f].get(m.group(1), 0) + 1
        m = re.search(r"AT_ERR \S+ (\S+)", l); e = float(m.group(1)) if m else ("INF" if "inf mismatch" in l else "NAN" if "NaN at" in l else e)
        m = re.search(r"FLASH_ATTN_EXT\(hsk=(\d+),.*type_K=(\w+),(.*)\)", l)
        if m and e is not None:
            kind = "flat values %g" % (32*float(sc)) if "large_sum" in l else "random"
            if kind != "random" or sc == "1": d.setdefault((kind, int(m.group(1)), m.group(2), int(kv)), {})[f] = e
            e = None
print("launch log lines per kernel:", K)
s = lambda x: x if isinstance(x, str) or x is None else "%.2e" % x
for k in sorted(d, key=str): print(*k, "| matrix (default)", s(d[k].get("default")), "| tile (FP32 total)", s(d[k].get("tile")))
