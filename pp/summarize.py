#!/usr/bin/env python3
"""summarize.py ROWS.jsonl: one line per row (rc, FAIL/OK counts, stdout md5) and the gate verdict for the mmvf pin."""
import json
import sys

rows = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8") if l.strip()]
ok = True
md5 = {}
for r in rows:
    c = r.get("counts") or {}
    print("%-28s rc=%s fail=%s ok=%s md5=%s len=%s err=%s" % (r["name"], r.get("rc"), c.get(r"\bFAIL\b"), c.get(r"OK\b"),
          r.get("stdout_md5"), r.get("stdout_len"), r.get("error")))
    if r["name"].startswith("tbo_"):
        if r.get("rc") != 0 or c.get(r"\bFAIL\b", 1) != 0 or not c.get(r"OK\b"):
            ok = False
    if r["name"].startswith("greedy_"):
        if r.get("rc") != 0 or not r.get("stdout_len"):
            ok = False
        md5.setdefault(r["name"].split("_")[-1], set()).add(r.get("stdout_md5"))
for m, s in md5.items():
    print("md5 %s: %s" % (m, "IDENTICAL" if len(s) == 1 else "DIFFER %s" % sorted(s)))
    ok = ok and len(s) == 1 and None not in s
print("GATE", "PASS" if ok and md5 else "FAIL")
