"""flow.py FILE [FROM TO]: one line per request: m = main, s = summary; prompt read + cache, written, thought chars, calls; messages by role and size."""
import gzip, json, sys
d = json.load(gzip.open(sys.argv[1])); B = d["blobs"]; T = lambda r, k: (r.get("timings") or {}).get(k) or 0; lo, hi = (int(sys.argv[2]), int(sys.argv[3])) if len(sys.argv) > 3 else (0, 10**9)
for r in d["reqs"]:
    if lo <= r["n"] <= hi: print(r["n"], f"{r['t']:.0f}", "m" if B[r["tools"]] else "s", f"{T(r,'prompt_n')}+{T(r,'cache_n')} out {T(r,'predicted_n')} th {len(r['think'])} max {r['params'].get('max_tokens')} {r['finish']}", " ".join(B[h]["role"][0] + str(len(json.dumps(B[h]))) for h in r["msgs"])[-230:], [f"{c[0]} {c[1][:70]}" for c in r["calls"].values()][:4], (r["error"] or "")[:60])
