#!/usr/bin/env python3
"""Diagnostic: where the spilled-expert prefill time goes on Vulkan. Runs llama-bench (arm d = base + upload stats) with
GGML_VK_UPLOAD_STATS=1 and records the stats line + wall time. Configs: -ncmoe 99 with -lm mmap / none, pp512 / pp2048 / tg64,
ub 512 and 2048. usage: diag.py --work W --models q4,fn"""
import argparse, json, os, subprocess, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vk  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--models", default="q4,fn")
    ns = ap.parse_args()
    W = ns.work; out = os.path.join(W, "out"); os.makedirs(out, exist_ok=True)
    bins = json.load(open(os.path.join(W, "bins.json"), encoding="utf-8"))
    env = dict(os.environ, GGML_VK_UPLOAD_STATS="1")
    exe = vk.bin_of(bins, "d", "llama-bench")
    lines = []
    for m in ns.models.split(","):
        for lm in ("mmap", "none"):
            for test in (["-p", "512", "-n", "0", "-ub", "512"], ["-p", "2048", "-n", "0", "-ub", "2048"], ["-p", "0", "-n", "64"]):
                args = [exe, "-m", vk.model_path(W, m), "-ngl", "999", "-fa", "1", "-ncmoe", "99", "-lm", lm, "-r", "2", "-o", "jsonl"] + test
                t = time.time()
                r = subprocess.run(args, capture_output=True, text=True, cwd=os.path.dirname(exe), timeout=3600, env=env)
                wall = time.time() - t
                ts = [json.loads(l).get("avg_ts") for l in r.stdout.splitlines() if l.startswith("{")]
                st = [l for l in r.stderr.splitlines() if l.startswith("VK_UPLOAD_STATS")]
                line = "%s lm=%s %s rc=%d wall=%.1fs ts=%s %s" % (m, lm, " ".join(test), r.returncode, wall, ts, st[-1] if st else "NO_STATS")
                vk.log(line); lines.append(line)
    open(os.path.join(out, "diag.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
