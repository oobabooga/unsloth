#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Adapted from o1 row 268. Both binaries carry #792 and #802. Only the test binary carries 108-fa-pack-k8.
import json, os, subprocess, sys, filecmp
from pathlib import Path

exe, out = sys.argv[1], Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
QT = 64

def engaged(nth, n, d, h):
    return n >= QT and d in (256, 512)
CASES = [  # nth, Q, KV, D, H, KVH, mode
    (8, 64, 4096, 256, 16, 8, "causal"), (8, 64, 4096, 512, 16, 2, "causal"), (8, 64, 1024, 256, 16, 8, "sparse"),
    (8, 63, 4096, 256, 16, 8, "causal"), (8, 65, 4096, 256, 16, 8, "causal"), (8, 95, 4096, 256, 16, 8, "sparse"),
    (8, 96, 4096, 256, 16, 8, "causal"), (8, 128, 4096, 256, 16, 8, "causal"), (8, 192, 4096, 512, 16, 2, "causal"),
    (8, 256, 4096, 256, 16, 8, "causal"), (8, 4, 4096, 256, 16, 8, "causal"), (8, 1, 4096, 512, 16, 2, "causal"),
    (12, 512, 4096, 256, 16, 4, "causal"), (12, 128, 2048, 256, 16, 4, "none"), (16, 64, 4096, 512, 16, 2, "causal"),
    (16, 128, 2048, 256, 16, 8, "sparse"), (16, 256, 4096, 256, 16, 8, "causal"), (8, 64, 1024, 128, 16, 4, "causal"),
]
rows, bad = [], 0
for c in CASES:
    nth, n, kv, d, h, kh, mode = c
    files, logs = {}, {}
    for arm in ("unset", "0", "trace", "1"):
        env = dict(os.environ, GGML_CPU_FA_QUERY_TILES="1"); env.pop("GGML_CPU_FA_PACK_K8", None)
        if arm != "unset":
            env["GGML_CPU_FA_PACK_K8"] = arm
        f = out / f"c{nth}_{n}_{kv}_{d}_{h}_{kh}_{mode}_{arm}.bin"
        r = subprocess.run([exe, *map(str, c), str(f)], env=env, capture_output=True, text=True, timeout=600)
        if r.returncode != 0:
            print(f"case {c} arm {arm} rc {r.returncode}: {r.stderr[-300:]}"); bad += 1
        files[arm] = f
        logs[arm] = sum("GGML_CPU_FA_PACK_K8 D=" in l for l in r.stderr.splitlines())
    eq = all(files[x].exists() and filecmp.cmp(files["unset"], files[x], shallow=False) for x in ("0", "trace", "1"))
    exp = engaged(nth, n, d, h)
    row = {"case": c, "equal": eq, "expect_engaged": exp, "trace_lines": logs["trace"],
           "silent_off": logs["unset"] == 0 and logs["0"] == 0 and logs["1"] == 0}
    ok = eq and row["silent_off"] and (exp == (logs["trace"] > 0))
    bad += not ok
    rows.append(row)
    print(("ok  " if ok else "BAD ") + json.dumps(row))
    for x in files.values():
        x.unlink(missing_ok=True)
(out / "unit.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
print(f"UNIT {'PASS' if not bad else 'FAIL'}: {len(rows)} cases, {sum(r['expect_engaged'] for r in rows)} engaged, {bad} bad")
sys.exit(1 if bad else 0)
