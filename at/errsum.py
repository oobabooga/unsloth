# SPDX-License-Identifier: AGPL-3.0-only
# mean error (NMSE against the CPU) per case over the seeds, before and after, and how often the new one is nearer
import glob, os, re, statistics as st, sys
d = {}
for p in glob.glob(sys.argv[1] + "/err_*_*.txt"):
    if p.endswith("err_rc.txt"): continue
    a, s = re.match(r"err_(\w+)_(\d+)\.txt", os.path.basename(p)).groups()
    for l in open(p, encoding="utf-8", errors="replace"):
        k = re.search(r"FLASH_ATTN_EXT\((.*?)\)", l); e = re.search(r"AT_ERR \S+ (\S+)", l)
        if k: d.setdefault(k.group(1), {}).setdefault(a, {})[s] = float(e.group(1)) if e else float("inf")
for k, v in sorted(d.items()):
    g = dict(x.split("=", 1) for x in re.sub(r"\[[^]]*\]", lambda m: m.group(0).replace(",", ";"), k).split(",") if "=" in x)
    print(" ".join("%s=%s" % (x, g.get(x)) for x in ("hsk", "nr23", "kv", "nb", "type_K")), "flat" if "large_sum" in k else "random", end=" ")
    for b, h in (("base", "head"), ("baseN", "headN")):
        if b in v and h in v: print("|", "gfx1151" if b == "base" else "discrete", "%.3e -> %.3e" % (st.mean(v[b].values()), st.mean(v[h].values())), "nearer or equal in %d of %d" % (sum(v[h][s] <= v[b][s] for s in v[h] if s in v[b]), len(v[h])), end=" ")
    print()
