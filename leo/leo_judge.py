#!/usr/bin/env python3
"""leo_judge.py OUTDIR [--title T] [--os linux|windows] [--timing]: judge the observations leo_probe.py wrote; writes OUTDIR/VERDICT.md + verdict.json.

Per head target (p345, pall, p321) vs base, same job:
  build      head built (a head that fails to build where base built = REGRESSION; both fail = INCONCLUSIVE)
  tbo        head FAIL ids within base's FAIL ids, per op (new FAIL ids = REGRESSION); missing run = INCONCLUSIVE
  md5        every prompt's greedy md5 equals base's under the same n_ubatch (a head that grew n_ubatch is compared with the base -ub N arm)
  stability  server healthy, no crash, no OOM / HIP error line
  engage     p345 / pall on Linux, -cmoe + cache: batched MoE copies ("in N batched calls" > 0) on head and 0 on base, 0 with GGML_CUDA_COPY_BATCH=0
  timing     (--timing) prompt / decode tok/s medians per arm, head vs base delta against the base A/A delta and the rep spread
Verdict per target: REGRESSION if any check regresses; INCONCLUSIVE if a check could not be made; else NO_REGRESSION.
"""
import argparse
import json
import os
import re
import statistics as stt


def load(path):
    rows = []
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
    return rows


def batched(row):
    for l in row.get("batched_calls") or []:
        m = re.search(r"in ([\d.]+) batched calls", l)
        if m:
            return float(m.group(1))
    return None if not row.get("graceful_stop") else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--title", default="llama.cpp leo PRs on gfx1151")
    ap.add_argument("--os", default="linux")
    ap.add_argument("--timing", action="store_true")
    ns = ap.parse_args()
    O = ns.out
    st_lines = open(os.path.join(O, "build_status.txt"), "r", encoding="utf-8", errors="replace").read().splitlines() \
        if os.path.exists(os.path.join(O, "build_status.txt")) else []
    built = {}
    for l in st_lines:
        m = re.match(r"\s*build (\S+) rc=(\S+)", l)
        if m:
            built[m.group(1)] = m.group(2) == "0"
    trees = [l for l in st_lines if l.startswith("tree ")]
    tbo = load(os.path.join(O, "tbo", "tbo.jsonl"))
    rows = load(os.path.join(O, "serve", "rows.jsonl"))
    heads = [h for h in ("p345", "pall", "p321") if h in built or any(r["bin"] == h for r in rows)]
    built_tbl = dict(built)
    md = ["# %s (%s)" % (ns.title, ns.os), "", "Trees (git write-tree after git apply, vs leo/TREES):", ""] + ["    " + t for t in trees] + [""]
    md += ["## Build", "", "| tree | built |", "|---|---|"] + ["| %s | %s |" % (k, "OK" if v else "FAILED") for k, v in built.items()] + [""]
    res = {}
    notes = {h: [] for h in heads}
    bad = {h: [] for h in heads}
    unk = {h: [] for h in heads}
    for h in heads:
        if not built.get("base"):
            unk[h].append("base did not build")
        if h in built and not built[h]:
            (bad if built.get("base") else unk)[h].append("head build FAILED")
        if h not in built:
            unk[h].append("no build record")
        if built.get(h + "h"):
            notes[h].append("the PR alone does not build here; the checks below ran on %sh = the PR + leo/hipfix.patch (hip.h: #define cudaDriverGetVersion hipDriverGetVersion), a test-only fix" % h)
    # tbo
    if tbo:
        md += ["## test-backend-ops -b ROCm0", "", "| tree | op | rc | OK | FAIL | not supported | FAIL ids |", "|---|---|---|---|---|---|---|"]
        for r in tbo:
            md.append("| %s | %s | %s | %d | %d | %d | %s |" % (r["bin"], r["op"], r["rc"], r["ok"], r["fail"], r["unsupported"],
                                                             "; ".join(r["fail_ids"][:6]) + (" ..." if len(r["fail_ids"]) > 6 else "")))
        md.append("")
        bt = {r["op"]: r for r in tbo if r["bin"] == "base"}
        for h in heads:
            ht = {r["op"]: r for r in tbo if r["bin"] == h}
            if not ht:
                if h != "p321":
                    unk[h].append("no test-backend-ops run")
                continue
            for op, r in ht.items():
                b = bt.get(op)
                if b is None or r["ok"] + r["fail"] == 0:
                    unk[h].append("tbo %s: no comparable run" % op)
                    continue
                new = sorted(set(r["fail_ids"]) - set(b["fail_ids"]))
                if new:
                    bad[h].append("tbo %s: %d new FAIL ids: %s" % (op, len(new), "; ".join(new[:5])))
                notes[h].append("tbo %s: base %d OK / %d FAIL, head %d OK / %d FAIL, new FAIL ids %d" % (op, b["ok"], b["fail"], r["ok"], r["fail"], len(new)))
    # serve rows
    if rows:
        md += ["## Server runs (-fa on -c 16384 -np 1; 3 prompts + 128 greedy tokens)", "",
               "| arm | rep | env | n_ubatch | healthy | crashed | md5 p1 / p2 / p3 | prompt t/s | decode t/s | batched calls | errors |",
               "|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in rows:
            md.append("| %s | %d | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
                r["name"], r["rep"], ",".join("%s=%s" % kv for kv in r["env"].items()) or "-", r["n_ubatch"], r["healthy"], r["crashed"],
                " / ".join((p.get("md5") or "ERR")[:8] for p in r["prompts"]),
                " / ".join("%.0f" % (p.get("pps") or 0) for p in r["prompts"]),
                " / ".join("%.1f" % (p.get("tps") or 0) for p in r["prompts"]),
                batched(r), "; ".join(r["errors"][:2]).replace("|", "/")))
        md.append("")

        def md5s(r):
            return tuple(p.get("md5") for p in r["prompts"])

        base_by = {}
        for r in rows:
            if r["bin"] == "base" and r["healthy"] and len(r["prompts"]) == 3:
                base_by.setdefault((r["group"], r["n_ubatch"] or 512), []).append(md5s(r))
        # base A/A md5 determinism
        for k, v in base_by.items():
            if len(set(v)) > 1:
                md.append("WARNING base md5 not reproducible across reps in %s ub %s: %d distinct" % (k[0], k[1], len(set(v))))
        for r in rows:
            h = r["bin"]
            if h == "base" or h not in heads:
                continue
            if not r["healthy"] or r["crashed"] or r["errors"]:
                g0 = r["group"].split("_kill")[0].split("_fitu0")[0]
                if any(b["bin"] == "base" and b["group"] == g0 and (not b["healthy"] or b["crashed"]) for b in rows):
                    unk[h].append("%s r%d: fails like base (healthy=%s rc=%s): %s" % (r["name"], r["rep"], r["healthy"], r.get("rc"),
                                                                                    (r["errors"] or r.get("moe") or [""])[:1]))
                    continue
                bad[h].append("%s r%d: healthy=%s crashed=%s rc=%s errors=%s" % (r["name"], r["rep"], r["healthy"], r["crashed"], r.get("rc"), r["errors"][:2]))
                continue
            ub = r["n_ubatch"] or 512
            g = r["group"]
            cand = base_by.get((g, ub)) or base_by.get((g + "_ub%d" % ub, ub))
            if cand is None and g.startswith("A_pf1"):
                cand = base_by.get(("A_pf1", ub)) or base_by.get(("A_pf1_ub%d" % ub, ub))
            if not cand:
                unk[h].append("%s: no base arm at n_ubatch %d" % (r["name"], ub))
                continue
            ref = cand[0]
            eq = [a == b for a, b in zip(md5s(r), ref)]
            if not all(eq):
                bad[h].append("%s r%d (ub %d): md5 differs from base on prompts %s" % (r["name"], r["rep"], ub, [i + 1 for i, e in enumerate(eq) if not e]))
            elif r["rep"] == 0:
                notes[h].append("%s (ub %d): md5 equal to base on 3/3 prompts" % (r["name"], ub))
        for r in rows:
            if r["bin"] == "base" and (not r["healthy"] or r["crashed"]):
                for h in heads:
                    unk[h].append("base arm %s r%d unhealthy" % (r["name"], r["rep"]))
        # engagement (Linux: graceful SIGTERM prints the MoE cache stats)
        for h in ("p345", "pall"):
            if h not in heads:
                continue
            hb = [batched(r) for r in rows if r["bin"] == h and r["group"] == "A_pf1"]
            bb = [batched(r) for r in rows if r["bin"] == "base" and r["group"] == "A_pf1"]
            kb = [batched(r) for r in rows if r["group"] == "A_pf1_kill"]
            msg = "engagement (A_pf1 batched calls per large ubatch): head %s, base %s, kill switch %s" % (hb, bb, kb)
            if hb and all(x is not None and x > 0 for x in hb) and all(x in (0.0, None) for x in bb):
                notes[h].append(msg + ": the HIP copy_regions path ran on head only")
            else:
                unk[h].append(msg + ": head copy path not shown to engage")
    else:
        for h in heads:
            unk[h].append("no server rows")
    # timing
    if ns.timing and rows:
        md += ["## Timing (medians over reps of the per-launch median over 3 prompts)", "",
               "| group | arm | n | prompt t/s median | spread (min-max) | decode t/s median | spread | prompt vs base | decode vs base |",
               "|---|---|---|---|---|---|---|---|---|"]
        for g in sorted(set(r["group"] for r in rows)):
            arms = {}
            for r in rows:
                if r["group"] == g and r["healthy"] and len(r["prompts"]) == 3 and "_ub" not in r["name"]:
                    lab = r["name"][len(g) + 1:] if r["name"].startswith(g + "_") else r["name"]
                    arms.setdefault(lab, []).append((stt.median(p.get("pps") or 0 for p in r["prompts"]), stt.median(p.get("tps") or 0 for p in r["prompts"])))
            bp = stt.median(x[0] for x in arms["base"]) if "base" in arms else None
            bd = stt.median(x[1] for x in arms["base"]) if "base" in arms else None
            for lab, v in arms.items():
                pp = [x[0] for x in v]
                dd = [x[1] for x in v]
                md.append("| %s | %s | %d | %.1f | %.1f-%.1f | %.2f | %.2f-%.2f | %s | %s |" % (
                    g, lab, len(v), stt.median(pp), min(pp), max(pp), stt.median(dd), min(dd), max(dd),
                    "%+.1f%%" % (100 * (stt.median(pp) / bp - 1)) if bp else "-", "%+.1f%%" % (100 * (stt.median(dd) / bd - 1)) if bd else "-"))
        md.append("")
        md.append("A/A = baseAA vs base (same binary, interleaved launches): any head delta inside the A/A delta and the rep spread is noise.")
        md.append("")
    md += ["## Verdicts", ""]
    for h in heads:
        v = "REGRESSION" if bad[h] else ("INCONCLUSIVE" if unk[h] else "NO_REGRESSION")
        res[h] = {"verdict": v, "regressions": bad[h], "unproven": unk[h], "notes": notes[h]}
        md.append("### %s: %s" % (h, v))
        md += ["- REGRESSION: " + x for x in bad[h]] + ["- unproven: " + x for x in unk[h]] + ["- " + x for x in notes[h]] + [""]
    md += ["## Not tested here", "",
           "- gfx1201 / R9700 (RDNA4 discrete): not in this pool (only gfx1151 Strix Halo, Radeon 8060S, unified memory).",
           "- Discrete-VRAM AMD behaviour: gfx1151 is UMA; the device reports GTT (system RAM) as free device memory, so fit / ubatch growth / cache auto-size see unified memory.",
           "- NVIDIA / CUDA, Vulkan, Metal, multi GPU: not on this host.",
           "- Windows: %s." % ("this job" if ns.os == "windows" else "separate workflow"), ""]
    with open(os.path.join(O, "VERDICT.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    with open(os.path.join(O, "verdict.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
