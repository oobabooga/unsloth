#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""summ193chk.py OUT: PASS when the HIP build (gfx1151;gfx1201) of c89cff04 ran, test-hc-prompt-gate passed, test-backend-ops
-o HC_PROMPT_FUSE passed in S and HC with the fusing line only under HC, and one S / HC server launch each (Qwen4 UD-Q4_K_XL, Studio
argv) gave identical greedy text (d0 + 2 ident prompts) with the GGML_HIP_HC_PROMPT_FUSE=1 line under HC only. Else FAIL / VOID."""
import json, os, sys

out = sys.argv[1]
S = json.load(open(os.path.join(out, "r193_status.json"), encoding="utf-8"))
why = []
if S.get("void"):
    why.append("void %s" % S["void"])
ops = S.get("ops") or {}
for k, o in ops.items():
    if not o.get("ok_gate"):
        why.append("op gate failed %s" % k)
    if o["S"].get("any_fuse_lines") or not o["ON"].get("fuse_lines"):
        why.append("op fusing lines S %s HC %s" % (o["S"].get("any_fuse_lines"), o["ON"].get("fuse_lines")))
if not ops:
    why.append("no op run")
g = S.get("gate_test") or {}
if g.get("rc") != 0:
    why.append("gate unit test rc %s" % g.get("rc"))
e = (S.get("eng") or {}).get("q4") or {}
s_, h = e.get("S") or {}, e.get("HC") or {}
if s_.get("error") or h.get("error") or not s_.get("md5") or not h.get("md5"):
    why.append("server launch error S %s HC %s" % (s_.get("error"), h.get("error")))
else:
    if (s_.get("md5"), s_.get("ident")) != (h.get("md5"), h.get("ident")):
        why.append("greedy text differs")
    if (s_.get("lines") or {}).get("ANY_HC_FUSE", 0) or not (h.get("lines") or {}).get("GGML_HIP_HC_PROMPT_FUSE", 0):
        why.append("server engagement S %s HC %s" % (s_.get("lines"), h.get("lines")))
verdict = "PASS" if not why else ("VOID" if S.get("void") or not ops else "FAIL")
res = {"verdict": verdict, "why": why, "ops": {k: {a: {x: o[a].get(x) for x in ("ok", "total", "rc", "fuse_lines", "any_fuse_lines")} for a in ("S", "ON")} for k, o in ops.items()},
       "gate": g, "S": s_, "HC": h, "build_s": S.get("build_s"), "devices": S.get("devices"), "studio_argv": ((S.get("studio") or {}).get("q4") or {}).get("source")}
json.dump(res, open(os.path.join(out, "verdict193chk.json"), "w", encoding="utf-8"), indent=1)
txt = "# c89cff04 HIP check on AMD CI gfx1151\n\n" + json.dumps(res, indent=1) + "\n\nVERDICT %s %s\n" % (verdict, "; ".join(why))
open(os.path.join(out, "SUMMARY193CHK.md"), "w", encoding="utf-8").write(txt)
print(txt)
