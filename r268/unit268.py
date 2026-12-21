#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Row 268 unit gate (o1 r193): the patch's own test-cpu-fa-query-tiles on this box with REAL thread teams (8/12/16 workers,
# the a1 proof only replayed big teams serially). Per case: switch unset, =0, =trace, =1 each in a fresh process; output
# buffers must be byte equal; trace must log exactly when the a1 predicate says the case engages.
# usage: unit268.py TEST_BIN OUTDIR
import json, os, subprocess, sys, filecmp
from pathlib import Path

exe, out = sys.argv[1], Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
QT = 64

def engaged(nth, n, d, h):
    # a1 r51 predicate (ops.cpp hunk), Q tile 64, row chunking as in ggml_compute_forward_flash_attn_ext_f16
    if nth <= 1 or n < QT or n > 2048 or h > 64 or d not in (256, 512):
        return False
    nr = n * h                                         # stock dispatcher geometry (ops.cpp, f16 FA, non-NUMA)
    cs = (nr + nth * 4 - 1) // (nth * 4)
    nchunk = (nr + cs - 1) // cs
    if nchunk < nth:
        nchunk = nth
    dr = (nr + nchunk - 1) // nchunk
    old, row = 0, 0
    while row < nr:
        k = min(dr - row % dr, n - row % n); old += (k + QT - 1) // QT; row += k
    jobs = ((n + QT - 1) // QT) * h
    slots = ((jobs + nth - 1) // nth) * nth
    return jobs >= nth and 8 * old >= 9 * slots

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
        env = dict(os.environ); env.pop("GGML_CPU_FA_QUERY_TILES", None)
        if arm != "unset":
            env["GGML_CPU_FA_QUERY_TILES"] = arm
        f = out / f"c{nth}_{n}_{kv}_{d}_{h}_{kh}_{mode}_{arm}.bin"
        r = subprocess.run([exe, *map(str, c), str(f)], env=env, capture_output=True, text=True, timeout=600)
        if r.returncode != 0:
            print(f"case {c} arm {arm} rc {r.returncode}: {r.stderr[-300:]}"); bad += 1
        files[arm] = f
        logs[arm] = sum("GGML_CPU_FA_QUERY_TILES Q=" in l for l in r.stderr.splitlines())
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
