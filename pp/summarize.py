import json, re, sys
rows = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8") if l.strip()]
ok = bool(rows)
for r in rows:
    c = r.get("counts") or {}
    print("%-24s rc=%s FAIL=%s OK=%s key=%s" % (r["name"], r.get("rc"), c.get(r"\bFAIL\b"), c.get(r"\bOK\b"), (r.get("key") or "")[-400:] if isinstance(r.get("key"), str) else r.get("key")))
    if r.get("rc") != 0 or c.get(r"\bFAIL\b", 1) != 0 or not c.get(r"\bOK\b"):
        ok = False
print("GATE", "PASS" if ok else "FAIL")
