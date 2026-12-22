#!/usr/bin/env python3
"""row 407: Qwen3.5-9B (head 256, 4 query heads per KV head) on gfx1151, exclusive: tile attention kernel against the matrix (WMMA) kernel on prompts, F16 KV, with Q8_0 KV as the control.
b13559 (commit checked) + pin.patch for the pin arm; test-only switch R407_TILE=1 routes prompt batches to the tile kernel. Calls of both kernels are counted, an arm on the wrong kernel is void."""
import argparse, collections, json, os, re, statistics as S, sys, time, traceback
import vks as V
import fa
import pinrun as P
log = V.log; ST = P.ST; ST["bench"] = {}
ARMS = [("matrix", "base", {}), ("tile", "base", {"R407_TILE": "1"}), ("tile, fp32 sum", "pin", {"R407_TILE": "1"}), ("matrix again", "base", {})]
_count = P.count_patch


def count_patch(Sd):
    _count(Sd); p = os.path.join(Sd, "ggml/src/ggml-cuda/fattn.cu"); q = open(p).read()
    a = "    if ((amd_wmma_available(cc) && gqa_opt_applies && Q->ne[0] <= 256)"; b = "            ggml_cuda_flash_attn_ext_mma_f16(ctx, dst);\n"; assert q.count(a) == 1 and q.count(b) == 1
    q = q.replace(a, "    static const char * t_tile = getenv(\"R407_TILE\");\n    if (t_tile != nullptr && Q->ne[1] > 8) {\n        return tile_kernel;\n    }\n" + a)
    q = q.replace(b, "            { static struct c { long n = 0; ~c() { fprintf(stderr, \"R407_MATRIX prompt batches %ld\\n\", n); } } t_c; t_c.n += dst->src[0]->ne[1] > 8; }\n" + b); open(p, "w").write(q)


P.count_patch = count_patch


def env(bins, b, sw, **k):
    e = P.env(bins[b], None, **k); e.pop("R407_TILE", None); e.update(sw); return e


def right(n, t):
    m = sum(map(int, re.findall(r"R407_MATRIX prompt batches (\d+)", t))); c = P.cnt(t).get("head 256 prompt batches", 0); ok = (m == 0 and c > 0) if n.startswith("tile") else (m > 0 and c == 0)
    return ok, "matrix %d, tile %d" % (m, c)


def table(sec, k, g):
    b = S.median(g["matrix"]); ST[sec][k] = {n: ["%.1f" % S.median(v), "%+.2f%%" % (100 * (S.median(v) / b - 1)), v] for n, v in g.items()}; log(sec, k, ST[sec][k]); P.save()


def calls(W, bins, m, tx, rounds=5):
    for kv in ("f16", "q8_0"):
        d = os.path.join(W, "ops.bin"); X = os.path.join(bins["base"], "fa_ref3"); rc, t = P.cap([X, "dump", m, tx, kv, d, "32768", "256", "2048,8192,32768"], "real.log", env(bins, "base", {}))
        if rc:
            ST["void"].append("dump %s %s" % (kv, t[-300:])); continue
        got = collections.defaultdict(lambda: collections.defaultdict(list))
        for rd in range(rounds):
            for i in range(4):
                n, b, sw = ARMS[(i + rd) % 4]; rc, t = P.cap([os.path.join(bins[b], "fa_ref3"), "time", "ROCm0", d, "30"], "time.log", env(bins, b, sw)); ok, c = right(n, t)
                if rc or not ok:
                    ST["void"].append("time %s %s rc %s %s" % (kv, n, rc, c))
                for k, us in re.findall(r"TIME n_kv (\d+) .*?median ([\d.]+) us", t):
                    got[int(k)][n].append(float(us))
        for k, g in sorted(got.items()):
            table("time", "kv %s, 512 queries, n_kv %d, us per call" % (kv, k), g)
        L = []
        for n, b, sw in ARMS[:3] + [("CPU", "base", {})]:
            o = os.path.join(W, "o%d.bin" % len(L)); rc, t = P.cap([os.path.join(bins[b], "fa_ref3"), "run", "CPU" if n == "CPU" else "ROCm0", d, o], "real.log", env(bins, b, sw)); L.append("%s=%s" % (n.replace(",", ""), o))
            if rc:
                ST["void"].append("run %s rc %s" % (n, rc))
        rc, t = P.cap([X, "cmp", d] + L, "real.log", env(bins, "base", {}, FA_NOEMU="1", FA_STRIDE="4")); g = collections.defaultdict(list)
        for y in t.splitlines():
            if y.startswith("RESULT "):
                q = [z.strip() for z in y[7:].split("|")]; g[int(q[0].split("/")[-1]), q[1]].append([float(z.split()[-1]) for z in q[2:]])
        for (nk, an), v in sorted(g.items()):
            c = list(zip(*v)); k = "kv %s, n_kv %d | %s" % (kv, nk, an); ST["fp64"][k] = "rms %.4f%%, worst %.3f%%" % (100 * S.median(c[3]), 100 * max(c[3])); log("fp64", k, ST["fp64"][k])
        if not g:
            ST["void"].append("no fp64 result " + kv)
        for y in L + ["x=" + d]:
            os.remove(y.split("=")[1])
        summary()


def prompts(W, bins, m, tx, rounds, t_end):
    for kv in ("f16", "q8_0"):
        for what, N, sl in (("one prompt", "8192", None), ("one prompt", "32768", None), ("Studio cache, 4 chats", "8192", "4")):
            g = collections.defaultdict(list); C = {}; k = "kv %s, %s, %s tokens, tok/s" % (kv, what, N)
            for rd in range(rounds if kv == "f16" else 2):
                if time.time() > t_end:
                    ST["warn"].append("%s stopped after %d rounds" % (k, rd)); break
                for i in range(4):
                    n, b, sw = ARMS[(i + rd) % 4]
                    if sl:
                        rc, t = P.cap([os.path.join(bins[b], "fa_ref3"), "pp", m, tx, kv, N, "1"], "studio.log", env(bins, b, sw, FA_SLOTS=sl)); v = [float(a) for a, _ in re.findall(r"PP n \d+ \S+: ([\d.]+) tok/s, first quarter ([\d.]+)", t)]
                    else:
                        rc, t = P.cap([V.tool(bins[b], "llama-bench"), "-m", m, "-ngl", "99", "-fa", "1", "-b", "2048", "-ub", "512", "-ctk", kv, "-ctv", kv, "-p", N, "-n", "0", "-r", "2" if N == "8192" else "1", "-o", "jsonl"], "bench.log", env(bins, b, sw)); v = [json.loads(x)["avg_ts"] for x in t.splitlines() if x.startswith("{")]
                    ok, C[n] = right(n, t); g[n] += v
                    if rc or not ok or not v:
                        ST["void"].append("%s %s rc %s calls %s" % (k, n, rc, C[n]))
            if g:
                table("bench", k, g); ST["studio"][k] = C; summary()


def summary():
    L = ["# Row 407: tile against matrix attention kernel, Qwen3.5-9B, gfx1151 exclusive, b13559", "void: %s" % ST["void"], "warn: %s" % ST["warn"], "libraries: %s" % ST.get("libs"), "", "## Error against fp64, real tensors"] + ["- %s: %s" % x for x in ST["fp64"].items()]
    for t, s in (("Time per call", "time"), ("Prompt speed", "bench")):
        L += ["", "## " + t] + ["- %s: %s" % (k, "; ".join("%s %s (%s)" % (n, v[0], v[1]) for n, v in r.items())) for k, r in ST[s].items()]
    L += ["", "## Prompt batches served"] + ["- %s: %s" % x for x in ST["studio"].items()] + ["", "## Rounds"] + ["- %s | %s: %s" % (k, n, v[2]) for s in ("time", "bench") for k, r in ST[s].items() for n, v in r.items()]
    open(os.path.join(V.OUT, "SUMMARY.md"), "w").write("\n".join(L) + "\n"); P.save(); return L


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--work", required=True); ap.add_argument("--rounds", type=int, default=4); ap.add_argument("--budget-min", type=float, default=110); a = ap.parse_args()
    W = os.path.abspath(a.work); V.OUT = os.path.join(W, "out"); os.makedirs(V.OUT, exist_ok=True); t_end = time.time() + a.budget_min * 60; tx = os.path.join(P.HERE, "chat_q35.txt")
    try:
        repo, rev, fs = fa.HF["q35"]; f, sha, n = fs["q4"]; m = os.path.join(W, "m", f); ok, msg = V.fetch("https://huggingface.co/%s/resolve/%s/%s" % (repo, rev, f), m, sha, n); log("model", msg); bins = P.build(W)
        if not ok:
            ST["void"].append("download")
        elif bins:
            prompts(W, bins, m, tx, a.rounds, t_end); calls(W, bins, m, tx)
    except Exception:  # noqa: BLE001
        ST["void"].append(traceback.format_exc()[-1500:])
    print("\n".join(summary()), flush=True); return 0


if __name__ == "__main__":
    sys.exit(main())
