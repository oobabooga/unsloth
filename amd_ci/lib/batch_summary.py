#!/usr/bin/env python3
"""One verdict per target of a gpu_batch job, in one table, and a job that fails when any target has none.

Each target's Differential step wrote <out-root>/<label>/<kind>/verdict.json (or did not, when it
died). This reads them all, appends the table to the step summary, writes <out-root>/batch_summary.json,
and exits 1 when a target is missing or VOID / INCONCLUSIVE (announce.py's rule, per target): a batch
whose second target never ran must not read green because the first one did.

  python3 amd_ci/lib/batch_summary.py --out-root "$AMD_CI_WORK/out" --kind gpu t1=20795 t2=20801
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from announce import is_diagnostic, one_line, outcome, read_verdict  # noqa: E402


def collect(out_root: Path, kind: str, pairs: list[tuple[str, str]]) -> list[dict]:
    rows = []
    for label, pr in pairs:
        p = out_root / label / kind / "verdict.json"
        row = {"label": label, "pr": pr, "path": str(p)}
        if p.is_file():
            try:
                verdict, why = read_verdict(p)
                row.update(verdict = verdict, why = why, outcome = outcome(verdict, is_diagnostic(p)))
            except (OSError, ValueError) as e:
                row.update(verdict = "MISSING", why = f"invalid verdict.json: {e}", outcome = "HARNESS_ERROR")
        else:
            row.update(verdict = "MISSING", why = "no verdict.json: the target's differential did not complete",
                       outcome = "HARNESS_ERROR")
        rows.append(row)
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", required = True, type = Path)
    ap.add_argument("--kind", default = "gpu")
    ap.add_argument("targets", nargs = "+", help = "label=PR pairs, in order")
    a = ap.parse_args()
    pairs = [tuple(t.split("=", 1)) if "=" in t else (t, "?") for t in a.targets]
    rows = collect(a.out_root, a.kind, pairs)
    lines = ["## Batch: one verdict per target", "", "| target | PR | outcome | verdict | why |", "|---|---|---|---|---|"]
    lines += [f"| {r['label']} | {r['pr']} | {r['outcome']} | **{r['verdict']}** | {' '.join(str(r['why']).split()).replace('|', '/')[:300]} |" for r in rows]
    table = "\n".join(lines) + "\n"
    print(table)
    a.out_root.mkdir(parents = True, exist_ok = True)
    (a.out_root / "batch_summary.json").write_text(json.dumps(rows, indent = 2), encoding = "utf-8")
    summ = os.environ.get("GITHUB_STEP_SUMMARY")
    if summ:
        with open(summ, "a", encoding = "utf-8") as fh:
            fh.write(table)
    bad = [r for r in rows if r["outcome"] == "HARNESS_ERROR"]
    for r in bad:
        print(f"::error title=AMD CI outcome: HARNESS_ERROR::{r['label']} (PR {r['pr']}): {r['verdict']} - {one_line(r['why'])}")
    for r in rows:
        if r not in bad:
            level = "warning" if r["outcome"] == "REGRESSION_FOUND" else "notice"
            print(f"::{level} title=AMD CI outcome: {r['outcome']}::{r['label']} (PR {r['pr']}): {r['verdict']} - {one_line(r['why'])}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
