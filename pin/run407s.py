#!/usr/bin/env python3
"""Row 407, speed: prompts and decode with the block sum in the matrix (WMMA) attention kernel, gfx1151, exclusive runner. Same tree and arms as run407h.py; every arm except the tile one stays on the matrix kernel (calls counted).
Rule, fixed before the run (2026-12-23): this is an accuracy fix, so a block size ships if no cell is slower than -1% against the matrix kernel of today (medians, repeat of today within 1%, else the cell has no verdict).
The tile kernel with fp32 sums runs beside it, because it is as exact: where the block sum misses the bar, it is the other candidate for that cell."""
import argparse, collections, json, os, re, statistics as S, sys, time, traceback
import run407h as H
import vks as V
import pinrun as P
log = V.log; ST = H.ST; ST["speed"] = {}


def bench(bins, arms, m, key, rounds, t_end):
    for kv in ("f16", "q8_0"):
        g = collections.defaultdict(lambda: collections.defaultdict(list))
        for rd in range(rounds):
            if time.time() > t_end:
                ST["warn"].append("%s %s: stopped after %d rounds" % (key, kv, rd)); break
            for i in range(len(arms)):
                n, b, kind, sw = arms[(i + rd) % len(arms)]
                for w, ex in (("prompt", ["-p", "2048,8192,32768", "-n", "0"]), ("decode", ["-p", "0", "-n", "64"])):
                    rc, t = P.cap([V.tool(bins[b], "llama-bench"), "-m", m, "-ngl", "99", "-fa", "1", "-b", "2048", "-ub", "512", "-ctk", kv, "-ctv", kv, "-r", "1" if w == "prompt" else "3", "-o", "jsonl"] + ex, "bench.log", H.env(bins, b, sw)); ok, c = H.right(kind, t)
                    if rc or (w == "prompt" and not ok):
                        ST["void"].append("%s %s %s %s rc %s calls %s %s" % (key, kv, n, w, rc, c, t[-200:])); return
                    for x in t.splitlines():
                        if x.startswith("{"):
                            j = json.loads(x); g["prompt %d" % j["n_prompt"] if j["n_prompt"] else "decode"][n].append(j["avg_ts"])
            log(key, kv, "round", rd, {c: {n: round(S.median(v), 1) for n, v in a.items()} for c, a in g.items()})
        ST["speed"]["%s, %s" % (key, kv)] = {c: dict(a) for c, a in g.items()}; summary()


def summary():
    L = ["# Row 407: speed of the block sum in the matrix attention kernel, gfx1151 exclusive, b13559", "void: %s" % ST["void"], "warn: %s" % ST["warn"], "libraries: %s" % ST.get("libs")]; low = collections.defaultdict(list)
    for k, cells in ST["speed"].items():
        names = [n for n in next(iter(cells.values()), {}) if n != "matrix"]; L += ["", "## " + k, "| cell | matrix, tok/s | " + " | ".join(names) + " |", "|---|---|" + "---|" * len(names)]
        for c, a in cells.items():
            b = S.median(a["matrix"]); d = {n: 100 * (S.median(a[n]) / b - 1) for n in names}; aa = abs(d["matrix again"]); L.append("| %s | %.1f | " % (c, b) + " | ".join("%+.2f%%" % d[n] for n in names) + " |")
            for n in names:
                if n != "matrix again" and d[n] < -1:
                    low[n].append("%s %s %+.2f%%%s" % (k, c, d[n], " (no verdict, repeat off by %.2f%%)" % aa if aa > 1 else ""))
    L += ["", "## Rule (no cell below -1%)"] + ["- %s: %s" % (n, "MISS: " + "; ".join(low[n]) if low[n] else "PASS") for n in ST.get("cand", [])] + ["", "## Rounds"] + ["- %s | %s | %s: %s" % (k, c, n, [round(x, 1) for x in v]) for k, q in ST["speed"].items() for c, a in q.items() for n, v in a.items()]
    open(os.path.join(V.OUT, "SUMMARY.md"), "w").write("\n".join(L) + "\n"); P.save(); return L


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--work", required=True); ap.add_argument("--cells", required=True); ap.add_argument("--rounds", type=int, default=3); ap.add_argument("--budget-min", type=float, default=100); a = ap.parse_args()
    H.CELLS = tuple(map(int, a.cells.split(","))); W = os.path.abspath(a.work); V.OUT = os.path.join(W, "out"); os.makedirs(V.OUT, exist_ok=True); t_end = time.time() + a.budget_min * 60
    arms = [("matrix", "pin", "matrix", {})] + [("blocks of %d" % n, "b%d" % n, "matrix", {}) for n in H.CELLS] + [("tile, fp32 sums", "pin", "tile", {"R407_TILE": "1"}), ("matrix again", "pin", "matrix", {})]; ST["cand"] = [n for n, *_ in arms[1:-1]]
    try:
        bins = H.build(W)
        for k in ("Qwen3.5-9B, head 256", "Qwen3-4B, head 128", "gpt-oss-20b, head 64"):
            h, repo, rev, f, sha, n = H.HF[k]
            if not bins or ST["void"]:
                break
            m = os.path.join(W, "m", f); ok, msg = V.fetch("https://huggingface.co/%s/resolve/%s/%s" % (repo, rev, f), m, sha, n); log("model", msg)
            if not ok:
                ST["void"].append("download " + f); break
            H.HEAD[0], H.KEY[0] = h, k; bench(bins, arms, m, k, a.rounds, t_end); os.remove(m)
    except Exception:  # noqa: BLE001
        ST["void"].append(traceback.format_exc()[-1500:])
    print("\n".join(summary()), flush=True); return 0


if __name__ == "__main__":
    sys.exit(main())
