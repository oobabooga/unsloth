#!/usr/bin/env python3
"""Confirmation matrix cells on an AMD runner (Linux or Windows), driven through cmbench.py (same dir).

usage: run_cells.py --bins BINS.json --model GGUF --out DIR --cells A_cache,C_cpumoe,... [--rounds 5] [--cellspec CELLS.json] [--ctx N]
BINS.json: {"P0": dir, "P1": dir, "P2": dir, "M0": dir, "M1": dir, "M2": dir, "V0": dir, "V1": dir}; a cell whose bins are missing is skipped.
Per cell: one trial launch of the head arm (agent scenario, full log) whose engagement counts pick the argument set (first set whose
required regexes all match; else the first set, and the cell is marked NOT ENGAGED); then cmbench with >= 5 rotated rounds
(arms rotated per round, odd rounds reversed, one uncounted warm-up) and cmsumm with A/A and base:head comparisons.
"""
import argparse, json, os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cmbench  # noqa: E402

ENG = {"prefetch": r"host weight prefetch: depth", "devlookup": r"MoE cache lookups of small batches run on the device",
       "materialize": r"into host memory in [0-9.]+ s", "leo_whole": r"large ubatches are copied whole",
       "leo_routed": r"large ubatches are copied routed", "leo_any": r"large ubatches are copied (whole|routed)",
       "moecache": r"llama_moe_cache|moe_cache", "pf_disabled": r"host weight prefetch disabled", "rocm_err": r"ROCm error",
       "hcgate": r"HC_POST_GATE", "hcpost": r"DSV4_HC_POST"}
NG = ["-ngl", "99"]


def cells():
    return {
        # C1: #268 with the MoE cache, experts of 30 layers on the host (gfx1151 has no small VRAM: the placement emulates a spill)
        "A_cache": {"argsets": [NG + ["--fit", "off", "--n-cpu-moe", "30", "--moe-cache-mib", "4096"],
                                NG + ["--fit", "off", "--cpu-moe", "--moe-cache-mib", "8192"]],
                    "need": ["prefetch", "moecache"], "trial": "P1",
                    "arms": [("P0a", "P0", {}), ("P0b", "P0", {}), ("P1", "P1", {}), ("P2", "P2", {})],
                    "aa": "P0a,P0b", "vs": ["P0a:P1", "P0a:P2", "P1:P2"]},
        # C1b: Leo's timed auto default (P2) and #479's measured pick (P3, missing bins -> arm dropped), all experts on the host,
        # large ubatches; kill switches: forced whole on P1, forced routed on P2
        "C_cpumoe": {"argsets": [NG + ["--fit", "off", "--cpu-moe", "-ub", "2048", "-b", "2048"]],
                     "need": ["leo_any"], "trial": "P2",
                     "arms": [("P1a", "P1", {}), ("P1b", "P1", {}), ("P2", "P2", {}), ("P3", "P3", {}),
                              ("P1w", "P1", {"GGML_SCHED_PREFETCH_EXPERTS": "1"}), ("P2z", "P2", {"GGML_SCHED_PREFETCH_EXPERTS": "0"})],
                     "aa": "P1a,P1b", "vs": ["P1a:P2", "P1a:P3", "P1a:P1w", "P1a:P2z", "P1w:P2", "P2:P3"]},
        # C5 HIP: released prebuilt source (b12966-mix-e49c75f) vs + warp-shuffle fix (M1) and + graph pool fix (M2), all on the GPU
        "H_hip": {"argsets": [NG], "need": [], "trial": None,
                  "arms": [("M0a", "M0", {}), ("M0b", "M0", {}), ("M1", "M1", {}), ("M2", "M2", {})],
                  "aa": "M0a,M0b", "vs": ["M0a:M1", "M0a:M2"]},
        # C5 Vulkan: released prebuilt source (b12966-mix-e49c75f) vs + mixfix.diff (its Vulkan part = the hc_post gate fusion of
        # fork commit 408992ca84b, ported); public source only, no fork tree on the runner
        "V_vk": {"argsets": [NG], "need": [], "trial": None, "perflog": ["V0", "V1"],
                 "arms": [("V0a", "V0", {}), ("V0b", "V0", {}), ("V1", "V1", {})],
                 "aa": "V0a,V0b", "vs": ["V0a:V1"]},
        # C1 no-regression without host experts (everything on the GPU, default fit)
        "B_fit": {"argsets": [[]], "need": [], "trial": None,
                  "arms": [("P0a", "P0", {}), ("P0b", "P0", {}), ("P1", "P1", {}), ("P2", "P2", {})],
                  "aa": "P0a,P0b", "vs": ["P0a:P1", "P0a:P2"]},
    }


def log(out, s):
    line = "[%s] %s" % (time.strftime("%H:%M:%S"), s)
    print(line, flush=True)
    with open(os.path.join(out, "cells.log"), "a", encoding="utf-8") as f:
        f.write(line + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bins", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cells", required=True)
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--deadline", type=float, default=0, help="unix time after which no new cell starts")
    ap.add_argument("--cellspec", default="", help="JSON file of extra / replacement cells, same shape as cells(); arms as [name, bin, env]")
    ap.add_argument("--ctx", type=int, default=32768)
    ns = ap.parse_args()
    # every arm, base and head alike: pin #264's mmid.cu device printf crashes AMD cards without PCIe atomics (coordinator 12-05)
    os.environ["GGML_CUDA_MM_IDS_SORT"] = os.environ.get("GGML_CUDA_MM_IDS_SORT", "0")
    bins = json.load(open(ns.bins, encoding="utf-8"))
    os.makedirs(ns.out, exist_ok=True)
    C = cells()
    if ns.cellspec:
        for k, v in json.load(open(ns.cellspec, encoding="utf-8")).items():
            v["arms"] = [tuple(a) for a in v["arms"]]
            C[k] = v
    for name in ns.cells.split(","):
        c = C[name]
        if ns.deadline and time.time() > ns.deadline:
            log(ns.out, "cell %s SKIPPED: deadline" % name); continue
        missing = sorted({b for _, b, _ in c["arms"]} - set(bins))
        if missing:     # drop the arms without bins; the cell still needs both A/A copies and one more arm
            c = dict(c, arms=[a for a in c["arms"] if a[1] in bins])
            names = {a[0] for a in c["arms"]}
            c["vs"] = [v for v in c["vs"] if set(v.split(":")) <= names]
            if not set(c["aa"].split(",")) <= names or len(c["arms"]) < 3 or not c["vs"] or (c["trial"] and c["trial"] not in bins):
                log(ns.out, "cell %s SKIPPED: bins missing %s" % (name, missing)); continue
            log(ns.out, "cell %s: arms without bins dropped (%s)" % (name, missing))
        od = os.path.join(ns.out, name); os.makedirs(od, exist_ok=True)
        base = {"model": c.get("model") or ns.model, "rounds": ns.rounds, "ctx": ns.ctx, "scenarios": ["chat", "agent"], "engage": ENG, "port": 18431,
                "common": ["-lv", "4"]}   # loader / scheduler INFO lines (engagement regexes) print only at verbosity 4
        args = c["argsets"][0]; engaged = None
        if c["trial"]:
            engaged = False
            for i, aset in enumerate(c["argsets"]):
                arm = {"name": "trial%d_%s" % (i, c["trial"]), "bin": bins[c["trial"]], "args": aset, "env": {}}
                row = cmbench.one_launch(dict(base, scenarios=["agent"], keep_logs=True), arm, -9, od)
                with open(os.path.join(od, "trial.jsonl"), "a", encoding="utf-8") as f:
                    f.write(json.dumps(row) + "\n")
                ok = not row.get("error") and all(row["engage"].get(k, 0) > 0 for k in c["need"])
                log(ns.out, "cell %s trial %d args %s engage %s error %s -> %s" % (name, i, aset, row["engage"], row.get("error"),
                                                                                  "ENGAGED" if ok else "not engaged"))
                if ok:
                    args = aset; engaged = True; break
            if not engaged:
                log(ns.out, "cell %s NOT ENGAGED with any argument set: measured with %s anyway (verdict VOID)" % (name, args))
        for pb in c.get("perflog", []):     # uncounted engagement probe: per-op names of one chat (fusion names in the Vulkan perf log)
            arm = {"name": "perflog_%s" % pb, "bin": bins[pb], "args": args, "env": {"GGML_VK_PERF_LOGGER": "1", "GGML_VK_PERF_LOGGER_FREQUENCY": "50"}}
            row = cmbench.one_launch(dict(base, scenarios=["chat"], keep_logs=True), arm, -8, od)
            with open(os.path.join(od, "perflog.jsonl"), "a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
            log(ns.out, "cell %s perflog %s engage %s error %s" % (name, pb, row["engage"], row.get("error")))
        plan = dict(base, arms=[{"name": n, "bin": bins[b], "args": args, "env": e} for n, b, e in c["arms"]])
        pf = os.path.join(od, "plan.json")
        json.dump(plan, open(pf, "w", encoding="utf-8"), indent=1)
        log(ns.out, "cell %s start: %d arms x %d rounds, args %s" % (name, len(plan["arms"]), ns.rounds, args))
        t = time.time()
        with open(os.path.join(od, "bench.log"), "w", encoding="utf-8") as lf:
            rc = subprocess.call([sys.executable, "-u", os.path.join(HERE, "cmbench.py"), pf, od], stdout=lf, stderr=subprocess.STDOUT)
        log(ns.out, "cell %s cmbench rc=%s in %.0f s" % (name, rc, time.time() - t))
        cmd = [sys.executable, os.path.join(HERE, "cmsumm.py"), os.path.join(od, "rows.jsonl"), "--aa", c["aa"]]
        for v in c["vs"]:
            cmd += ["--vs", v]
        with open(os.path.join(od, "summary.txt"), "w", encoding="utf-8") as sf:
            sf.write("cell %s args %s engaged %s env GGML_CUDA_MM_IDS_SORT=%s (all arms)\n\n" % (name, args, engaged, os.environ["GGML_CUDA_MM_IDS_SORT"]))
            sf.flush()
            subprocess.call(cmd, stdout=sf, stderr=subprocess.STDOUT)
        print(open(os.path.join(od, "summary.txt"), encoding="utf-8").read(), flush=True)
    log(ns.out, "RUN_CELLS DONE")


if __name__ == "__main__":
    main()
