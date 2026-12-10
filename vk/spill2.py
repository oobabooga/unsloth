#!/usr/bin/env python3
"""A/B for the parallel staged-memcpy pin (arm p, kill switch arm p1 = GGML_VK_MEMCPY_THREADS=1, A/A arm b2).
Spilled: -ncmoe 99, -lm mmap (pageable host experts, staged uploads): pp512 / pp2048 / tg128, rotated rounds.
Unspilled sanity: everything on the GPU, pp512 / tg128. md5: llama-server greedy, spilled and unspilled.
usage: spill2.py --work W --models q4,fn --rounds 3 [--ncmoe 99]"""
import argparse, hashlib, json, os, subprocess, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vk  # noqa: E402

# the pin under test is arm "p"; set from --pin / --kill (default: parallel memcpy)
PIN = os.environ.get("SPILL2_PIN", "p")
KILL = dict(kv.split("=", 1) for kv in os.environ.get("SPILL2_KILL", "GGML_VK_MEMCPY_THREADS=1").split(","))
vk.ARM_ENV["p1"] = (PIN, KILL)
vk.ARM_ENV["p3"] = (PIN, {"GGML_VK_MEMCPY_THREADS": "3"})
if PIN != "p":
    vk.ARM_ENV["p"] = (PIN, {})


def bench(W, bins, m, arm, out, cfg, rd, ncmoe):
    args = [vk.bin_of(bins, arm, "llama-bench"), "-m", vk.model_path(W, m), "-ngl", "999", "-fa", "1", "-r", "3", "-o", "jsonl"]
    if cfg == "spill":
        args += ["-ncmoe", str(ncmoe), "-lm", "mmap", "-p", "512,2048", "-n", "128"]
    elif cfg == "pinned":
        args += ["-ncmoe", str(ncmoe), "-lm", "none", "-p", "512,2048", "-n", "128"]
    elif cfg == "low6":
        # a 6-core host: the process and llama.cpp's threads confined to 6 cores
        args += ["-ncmoe", str(ncmoe), "-lm", "mmap", "-p", "512", "-n", "128", "-t", "6"]
        if os.name != "nt":
            args = ["taskset", "-c", "0-5"] + args
    else:
        args += ["-p", "512", "-n", "128"]
    t = time.time()
    r = subprocess.run(args, capture_output=True, text=True, cwd=os.path.dirname(vk.bin_of(bins, arm, "llama-bench")), timeout=3600, env=vk.arm_env(arm))
    rows = []
    for l in r.stdout.splitlines():
        try:
            j = json.loads(l)
        except ValueError:
            continue
        rows.append({"model": m, "cfg": cfg, "arm": arm, "round": rd, "test": "pp%d" % j["n_prompt"] if j.get("n_gen", 0) == 0 else "tg%d" % j["n_gen"],
                     "ts": j.get("avg_ts"), "sd": j.get("stddev_ts")})
    with open(os.path.join(out, "p_bench.jsonl"), "a", encoding="utf-8") as f:
        for x in rows:
            f.write(json.dumps(x) + "\n")
    vk.log("bench %s %s %s r%d rc=%d %.0fs %s" % (m, cfg, arm, rd, r.returncode, time.time() - t, [(x["test"], round(x["ts"] or 0, 1)) for x in rows]))


def md5(W, bins, m, arm, out, cfg, ncmoe, wiki):
    args = vk.model_args(W, m, {}) + ["-c", "8192"] + (["-ncmoe", str(ncmoe)] if cfg == "spill" else [])
    s = vk.Server(vk.bin_of(bins, arm, "llama-server"), args, os.path.join(out, "p_srv_%s_%s_%s.log" % (m, cfg, arm)), env=vk.arm_env(arm))
    row = {"model": m, "cfg": cfg, "arm": arm, "loaded": s.ok}
    if s.ok:
        try:
            for tag, pr, n in (("d0", vk.PROMPT0, 64), ("p2k", wiki[:8000], 64)):
                r = s.complete(pr, n)
                row[tag] = {"md5": hashlib.md5(r["content"].encode("utf-8")).hexdigest(), "pp": r["timings"].get("prompt_per_second"),
                            "tg": r["timings"].get("predicted_per_second")}
        except Exception as ex:  # noqa: BLE001
            row["error"] = repr(ex)
    s.stop()
    with open(os.path.join(out, "p_md5.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")
    vk.log("md5 %s %s %s %s" % (m, cfg, arm, {k: (row[k]["md5"][:8], round(row[k]["pp"] or 0)) for k in ("d0", "p2k") if k in row} or row.get("error")))


def summ(out):
    import statistics as st
    rows = [json.loads(l) for l in open(os.path.join(out, "p_bench.jsonl"), encoding="utf-8")]
    lines = []
    for key in sorted({(r["model"], r["cfg"], r["test"]) for r in rows}):
        med = {}
        for a in ("base", "p", "p1", "p3", "b2"):
            v = [r["ts"] for r in rows if (r["model"], r["cfg"], r["test"]) == key and r["arm"] == a and r["ts"]]
            if v:
                med[a] = (st.median(v), min(v), max(v))
        if "base" in med:
            b = med["base"][0]
            lines.append("%s %s %s: " % key + " ".join("%s=%.1f[%.1f-%.1f](%+.1f%%)" % (a, *med[a], 100 * (med[a][0] / b - 1)) for a in med))
    try:
        mrows = [json.loads(l) for l in open(os.path.join(out, "p_md5.jsonl"), encoding="utf-8")]
        for key in sorted({(r["model"], r["cfg"]) for r in mrows}):
            rs = {r["arm"]: r for r in mrows if (r["model"], r["cfg"]) == key}
            for tag in ("d0", "p2k"):
                b = rs.get("base", {}).get(tag, {}).get("md5")
                lines.append("md5 %s %s %s: " % (key[0], key[1], tag) + " ".join("%s=%s%s" % (a, (rs[a].get(tag, {}).get("md5") or "NA")[:8],
                             "" if rs[a].get(tag, {}).get("md5") == b else "(DIFF)") for a in rs))
    except OSError:
        pass
    open(os.path.join(out, "p_summary.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--models", default="q4,fn")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--ncmoe", type=int, default=99)
    ap.add_argument("--summ", action="store_true")
    ap.add_argument("--low", type=int, default=1)
    ap.add_argument("--pinned", type=int, default=1)
    ns = ap.parse_args()
    W = ns.work; out = os.path.join(W, "out"); os.makedirs(out, exist_ok=True)
    if ns.summ:
        summ(out); return
    bins = json.load(open(os.path.join(W, "bins.json"), encoding="utf-8"))
    wiki = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "wiki.test.raw"), encoding="utf-8").read()
    arms = ["base", "p", "p1", "b2"]
    for m in ns.models.split(","):
        for cfg in ("spill", "gpu"):
            for arm in ("base", "p", "p1"):
                md5(W, bins, m, arm, out, cfg, ns.ncmoe, wiki)
        for rd in range(ns.rounds):
            order = arms[rd % 4:] + arms[:rd % 4]
            for arm in order:
                bench(W, bins, m, arm, out, "spill", rd, ns.ncmoe)
            for arm in order:
                bench(W, bins, m, arm, out, "gpu", rd, ns.ncmoe)
            if ns.pinned:
                bench(W, bins, m, "base", out, "pinned", rd, ns.ncmoe)
            if ns.low:
                for arm in (("base", "p3") if rd % 2 == 0 else ("p3", "base")):
                    bench(W, bins, m, arm, out, "low6", rd, ns.ncmoe)
    summ(out)
    open(os.path.join(out, "p_run.txt"), "w", encoding="utf-8").write("\n".join(vk.LOGL) + "\n")


if __name__ == "__main__":
    main()
