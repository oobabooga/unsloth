"""show.py FILE FROM TO [CHARS]: the requests FROM..TO of a recording: messages (shortened) and the reply. A message shown before is only named."""
import gzip, json, sys
d = json.load(gzip.open(sys.argv[1])); B = d["blobs"]; lo, hi = int(sys.argv[2]), int(sys.argv[3]); n = int(sys.argv[4]) if len(sys.argv) > 4 else 300; seen = set(); T = lambda r, k: (r.get("timings") or {}).get(k) or 0
def txt(m):
    c = m.get("content"); c = c if isinstance(c, str) else json.dumps(c, ensure_ascii=False); return (f"[thought {len(m['reasoning_content'])}: {m['reasoning_content'][:n // 2]!r}] " if m.get("reasoning_content") else "") + (c if len(c) <= n else c[:n * 2 // 3] + f" ...{len(c)}... " + c[-n // 3:]) + "".join(f" CALL {t['function']['name']} {t['function']['arguments'][:n]}" for t in m.get("tool_calls") or [])
for r in d["reqs"][lo:hi + 1]:
    print(f"\n#### {r['n']} at {r['t']} prompt {T(r, 'prompt_n')}+{T(r, 'cache_n')} out {T(r, 'predicted_n')} {r['finish']} {'main' if B[r['tools']] else 'side'} http {r.get('http')} {str(r['error'] or '')[:200]}")
    for h in r["msgs"]: print("  ", B[h]["role"], h, "(as before)" if h in seen else txt(B[h])); seen.add(h)
    print("   => thought:", repr(r["think"][:n * 2]), "\n   => text:", repr(r["text"][:n * 2]), "\n   => calls:", [[c[0], c[1][:n]] for c in r["calls"].values()])
