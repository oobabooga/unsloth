#!/usr/bin/env python3
"""Qwen4-35B-A3B on gfx1151: its long-context attention uses the SPARSE tile kernel, whose one-query calls are also summed in fp32 by the pin. Prompt and decode speed, today / pin / today again, F16 and Q8_0 KV. b13559, commit checked."""
import argparse, collections, json, os, statistics as S, sys, threading, time, traceback
import vks as V
import fa
import pinrun as P
log = V.log; ST = {"void": [], "warn": [], "bench": {}, "calls": {}}; P.ST["void"] = ST["void"]; ARMS = [("today", "base"), ("safe form", "all"), ("sparse in fp32 too", "pin"), ("today again", "base")]
REPO, REV = "unsloth/Qwen4-35B-A3B-GGUF", "3260a77d6f04ad2a5b227b1915b6a1d148140fad"
FILES = [("UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf", "a3279790ac5ed52479275f9d7877f473f98261620541184d51a46d4414e2cc3b", 11876524128), ("UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf", "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4", 11520258240)]
_run = V.run
def run(cmd, *a, **k):
    if "--target" in cmd and "llama-perplexity" in cmd:
        i = cmd.index("--target"); cmd = cmd[:i + 1] + ["llama", "llama-bench", "test-backend-ops", "test-fattn-sum"] + cmd[cmd.index("-j"):]
    return _run(cmd, *a, **k)
V.run = run


def save():
    L = ["# Qwen4-35B-A3B UD-IQ2_XXS, tile pin against today, gfx1151, shared runner", "void: %s" % ST["void"], "warn: %s" % ST["warn"], "", "tests: %s" % ST.get("tests"), "", "| test | today, tok/s | safe form | median of rounds | sparse in fp32 too | median of rounds | repeat |", "|---|---|---|---|---|---|---|"]
    for k, g in ST["bench"].items():
        if len(g) == 4:
            b = S.median(g["today"]); D = lambda n: "%+.2f%%" % (100 * (S.median(g[n]) / b - 1)); M = lambda n: "%+.2f%%" % (100 * (S.median(x / y for x, y in zip(g[n], g["today"])) - 1))  # noqa: E731
            L.append("| %s | %.2f | %s | %s | %s | %s | %s |" % (k, b, D("safe form"), M("safe form"), D("sparse in fp32 too"), M("sparse in fp32 too"), D("today again")))
    L += ["", "## Tile kernel calls"] + ["- %s: %s" % x for x in ST["calls"].items()]; open(os.path.join(V.OUT, "SUMMARY.md"), "w").write("\n".join(L) + "\n"); json.dump(ST, open(os.path.join(V.OUT, "status.json"), "w"), indent=1); return L


def bench(bins, m, rounds, t_end):
    for rd in range(rounds):
        if time.time() > t_end:
            ST["warn"].append("stopped after %d rounds" % rd); break
        for kv in ("f16", "q8_0"):
            for i in range(4):
                n, b = ARMS[(i + rd) % 4]
                for sh, want in ((["-p", "8192", "-n", "128", "-d", "0"], 2), (["-p", "512", "-n", "128", "-d", "16384,32768"], 4)):
                    rc, t = P.cap([V.tool(bins[b], "llama-bench"), "-m", m, "-ngl", "99", "-fa", "1", "-b", "2048", "-ub", "512", "-ctk", kv, "-ctv", kv, "-r", "1", "-o", "jsonl"] + sh, "bench.log", P.env(bins[b])); R = [json.loads(x) for x in t.splitlines() if x.startswith("{")]; c = P.cnt(t); ST["calls"]["%s, %s, depth %s" % (n, kv, sh[-1])] = c
                    if rc or len(R) != want or (want == 4 and not sum(v for k, v in c.items() if k.endswith("sparse"))):
                        ST["void"].append("bench %s %s %s rc %s rows %d calls %s" % (n, kv, sh, rc, len(R), c))
                        if rc and rd == 0:
                            log(t[-1500:]); save(); return
                    for j in R:
                        ST["bench"].setdefault("%s KV, %s" % (kv, "prompt %d after %d" % (j["n_prompt"], j["n_depth"]) if j["n_prompt"] else "decode after %d" % j["n_depth"]), {}).setdefault(n, []).append(round(j["avg_ts"], 3))
        log("round", rd, "\n".join(save()[5:]))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--work", required=True); ap.add_argument("--rounds", type=int, default=6); a = ap.parse_args(); W = os.path.abspath(a.work); V.OUT = os.path.join(W, "out"); os.makedirs(V.OUT, exist_ok=True); R = []; t_end = time.time() + 165 * 60
    th = threading.Thread(target=lambda: R.extend(V.fetch("https://huggingface.co/%s/resolve/%s/%s" % (REPO, REV, f), os.path.join(W, "m", os.path.basename(f)), s, n) for f, s, n in FILES)); th.start()
    try:
        bins = P.build(W); th.join(); log("models", R)
        if len(R) != 2 or not all(x[0] for x in R):
            ST["void"].append("download %s" % R)
        elif bins:
            T = ST["tests"] = {}
            for n, b in ARMS[:3]:
                rc, t = P.cap([V.tool(bins[b], "test-fattn-sum")], "test_sum.log", P.env(bins[b])); T["fp64 test, " + n] = "exit %d" % rc
                if (rc != 0) != (b == "base"):
                    ST["void"].append("fp64 test %s exit %d" % (n, rc))
            rc, t = P.cap([V.tool(bins["all"], "test-backend-ops"), "test", "-b", "ROCm0", "-o", "FLASH_ATTN_EXT"], "ops.log", P.env(bins["all"])); T["FLASH_ATTN_EXT, safe form"] = (__import__("re").findall(r"\d+/\d+ tests passed", t) or [None])[-1]
            if rc:
                ST["void"].append("op tests exit %d" % rc)
            save()
            bench(bins, os.path.join(W, "m", os.path.basename(FILES[0][0])), a.rounds, t_end)
    except Exception:  # noqa: BLE001
        ST["void"].append(traceback.format_exc()[-1500:])
    print("\n".join(save()), flush=True); return 0


if __name__ == "__main__":
    sys.exit(main())
