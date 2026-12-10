#!/usr/bin/env python3
"""Spilled-expert Vulkan scoping on gfx1151 (all routed experts kept in host memory with -ncmoe 99).
A) llama-bench pp512 / pp2048 / tg128, load mode mmap (pageable host experts: per-upload staging + full sync on Vulkan)
   vs none (experts read into the backend's host buffer type: pinned, async copy). The gap bounds item 1 (a bounded
   host-visible ring for pageable uploads).
B) llama-server decode and 2K prefill with the MoE cache off / on (--moe-cache-mib), mmap, -ncmoe 99. Bounds item 5.
usage: spill.py --work W --models q4,fn"""
import argparse, json, os, subprocess, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vk  # noqa: E402


def bench(W, bins, m, lm, out, tag, extra=()):
    args = [vk.bin_of(bins, "base", "llama-bench"), "-m", vk.model_path(W, m), "-ngl", "999", "-ncmoe", "99", "-fa", "1",
            "-p", "512,2048", "-n", "128", "-r", "3", "-lm", lm, "-o", "jsonl"] + list(extra)
    t = time.time()
    r = subprocess.run(args, capture_output=True, text=True, cwd=os.path.dirname(args[0]), timeout=3600)
    rows = []
    for l in r.stdout.splitlines():
        try:
            j = json.loads(l)
        except ValueError:
            continue
        rows.append({"model": m, "tag": tag, "lm": lm, "n_prompt": j.get("n_prompt"), "n_gen": j.get("n_gen"), "ts": j.get("avg_ts"), "sd": j.get("stddev_ts")})
    with open(os.path.join(out, "spill_bench.jsonl"), "a", encoding="utf-8") as f:
        for x in rows:
            f.write(json.dumps(x) + "\n")
    vk.log("bench %s %s rc=%d %.0fs %s %s" % (m, tag, r.returncode, time.time() - t, [(x["n_prompt"], x["n_gen"], round(x["ts"] or 0, 1)) for x in rows],
                                             "" if r.returncode == 0 else r.stderr[-300:]))


def server(W, bins, m, cache, out, wiki):
    args = vk.model_args(W, m, {}) + ["-ncmoe", "99", "-c", "8192"]
    if cache:
        args += ["--moe-cache-mib", str(cache)]
    s = vk.Server(vk.bin_of(bins, "base", "llama-server"), args, os.path.join(out, "spill_srv_%s_%s.log" % (m, cache)))
    row = {"model": m, "cache_mib": cache, "loaded": s.ok}
    if s.ok:
        try:
            s.complete("Hello", 8)
            for tag, pr, n in (("d0", vk.PROMPT0, 128), ("p2k", wiki[:8000], 64), ("d0b", vk.PROMPT0, 128)):
                r = s.complete(pr, n)
                tm = r.get("timings", {})
                row[tag] = {"tg": tm.get("predicted_per_second"), "pp": tm.get("prompt_per_second"), "pn": tm.get("prompt_n")}
        except Exception as ex:  # noqa: BLE001
            row["error"] = repr(ex)
    s.stop()
    with open(os.path.join(out, "spill_srv.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")
    vk.log("server %s cache=%s %s" % (m, cache, {k: row[k] for k in row if k in ("d0", "p2k", "d0b", "error", "loaded")}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--models", default="q4,fn")
    ns = ap.parse_args()
    W = ns.work; out = os.path.join(W, "out"); os.makedirs(out, exist_ok=True)
    bins = json.load(open(os.path.join(W, "bins.json"), encoding="utf-8"))
    wiki = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "wiki.test.raw"), encoding="utf-8").read()
    for m in ns.models.split(","):
        for rd in range(2):
            for lm in (("mmap", "none") if rd == 0 else ("none", "mmap")):
                bench(W, bins, m, lm, out, "r%d" % rd)
        for cache in (0, 4096, 16384):
            server(W, bins, m, cache, out, wiki)
    open(os.path.join(out, "spill_run.txt"), "w", encoding="utf-8").write("\n".join(vk.LOGL) + "\n")


if __name__ == "__main__":
    main()
