# SPDX-License-Identifier: AGPL-3.0-only
# medians over the rounds, head/base (above 1.0 = head is faster), spread = largest / smallest of the base rounds
import glob, json, os, re, statistics as st, sys
O = sys.argv[1]; d = {}
for p in glob.glob(O + "/perf_*_*.txt"):
    a, k = re.match(r"perf_(\w+)_(\d+)\.txt", os.path.basename(p)).groups()
    key = None
    for l in open(p, encoding="utf-8", errors="replace"):
        m = re.search(r"FLASH_ATTN_EXT\((.*?)\):", l); key = m.group(1) if m else key
        m = re.search(r"([\d.]+) us/run", l)
        if m and key: d.setdefault(("us", key), {}).setdefault(a, []).append(1 / float(m.group(1)))
for p in glob.glob(O + "/bench_*.jsonl"):
    m = re.match(r"bench_(.+)_(\w+)_(\d+)\.jsonl", os.path.basename(p))
    for l in open(p):
        if l.startswith("{"): j = json.loads(l); d.setdefault(("t/s", m.group(1) + " %d" % j["n_prompt"]), {}).setdefault(m.group(2), []).append(j["avg_ts"])
for (u, k), v in sorted(d.items()):
    q = {a: st.median(x) for a, x in v.items()}; f = (lambda x: "%.1f" % (1 / x)) if u == "us" else (lambda x: "%.1f" % x)
    r = lambda a, b: "%.3f" % (q[a] / q[b]) if a in q and b in q else "-"
    print(u, k, "| base", f(q["base"]) if "base" in q else "-", "head/base", r("head", "base"), "| discrete path: base", f(q["baseN"]) if "baseN" in q else "-", "head/base", r("headN", "baseN"),
          "| spread", " ".join("%s %.3f" % (a, max(x) / min(x)) for a, x in sorted(v.items())), "n", min(len(x) for x in v.values()))
