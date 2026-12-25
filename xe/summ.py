#!/usr/bin/env python3
"""summ.py OUTDIR [REF_ARM]: median [min-max] per arm x scenario from rows.jsonl.
pp512 / pp8k: prompt tok/s (client clock: prompt_tokens / ttft). d0 / d16k / chat / copy: decode tok/s (client clock).
chat ttft: median over all chat turns (s). Ratio row: arm / REF_ARM median. Also accepted-draft counts when the server reports them."""
import json, statistics as st, sys
from collections import defaultdict
d = sys.argv[1]
ref = sys.argv[2] if len(sys.argv) > 2 else None
rows = [json.loads(l) for l in open(d + "/rows.jsonl")]
V = defaultdict(list); peak = defaultdict(int); errs = defaultdict(int); arms = []
for r in rows:
    a = r["arm"]
    if a not in arms:
        arms.append(a)
    if r["status"] == "peak":
        peak[a] = max(peak[a], r.get("vram_mib") or 0); continue
    if r["status"] == "prompt": continue   # the text the engine read, logged once per start
    if r["status"] != "ok":
        errs[a] += 1; continue
    s = r["scen"]
    if s.startswith("pp"):
        V[(a, s)].append(r.get("pp"))
    else:
        V[(a, s)].append(r.get("dec"))
    if s == "chat":
        V[(a, "chat_ttft")].append(r.get("ttft"))
SC = [s for s in ["pp512", "pp8k", "d0", "d16k", "chat", "copy", "chat_ttft"] if any((a, s) in V for a in arms)]
def f(x):
    x = [v for v in x if v is not None]
    if not x:
        return "-", None
    m = st.median(x)
    return ("%.3f [%.3f-%.3f]" if m < 10 else "%.1f [%.1f-%.1f]") % (m, min(x), max(x)), m
print("| arm | " + " | ".join(SC) + " | peak MiB | err |")
print("|---" * (len(SC) + 3) + "|")
med = {}
for a in arms:
    cells = []
    for s in SC:
        t, m = f(V.get((a, s), [])); med[(a, s)] = m; cells.append(t)
    print("| %s | %s | %d | %d |" % (a, " | ".join(cells), peak[a], errs[a]))
if ref:
    print("\nratio vs %s (median / median; chat_ttft: lower is better)\n" % ref)
    print("| arm | " + " | ".join(SC) + " |"); print("|---" * (len(SC) + 1) + "|")
    for a in arms:
        print("| %s | %s |" % (a, " | ".join("%.2fx" % (med[(a, s)] / med[(ref, s)]) if med.get((a, s)) and med.get((ref, s)) else "-" for s in SC)))
# A/A pairs
for a in arms:
    if a.endswith("_aa") and a[:-3] in arms:
        b = a[:-3]
        print("A/A %s: " % b + ", ".join("%s %+.2f%%" % (s, 100 * (med[(a, s)] / med[(b, s)] - 1)) for s in SC if med.get((a, s)) and med.get((b, s))))
# draft acceptance (servers that report timings.draft_n / draft_n_accepted): accepted / drafted, summed over the scenario's requests
acc = defaultdict(lambda: [0, 0])
for r in rows:
    if r["status"] == "ok" and r.get("draft_n"):
        acc[(r["arm"], r["scen"])][0] += r.get("draft_acc") or 0; acc[(r["arm"], r["scen"])][1] += r["draft_n"]
if acc:
    print("\nacceptance (accepted / drafted)")
    for a in arms:
        c = ", ".join("%s %.3f (%d/%d)" % (s, acc[(a, s)][0] / acc[(a, s)][1], acc[(a, s)][0], acc[(a, s)][1]) for s in ["d0", "d16k", "chat", "copy"] if acc.get((a, s)) and acc[(a, s)][1])
        if c:
            print("- %s: %s" % (a, c))
