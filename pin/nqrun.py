#!/usr/bin/env python3
"""Calls with 1 to 5 queries (decode, MTP drafts) of the tile attention kernel at 16K / 32K / 64K cells, Gemma-4-26B-A4B: today's fp16 sum against the pin (one-query tiles keep today's sum). Then decode with MTP after a 60K prompt.
b13559 (commit checked). Also leaves the gfx1201 binaries of both arms in out/ for a run on an R9700."""
import collections, json, os, re, signal, statistics as S, subprocess, sys, threading, time, traceback, urllib.request, argparse
import vks as V
import fa
import pinrun as P
log = V.log; HERE = P.HERE; ST = {"void": [], "warn": [], "time": {}, "fp64": {}, "mtp": {}, "calls": {}}; P.ST["void"] = ST["void"]; ARMS = [("today", "base"), ("pin", "pin"), ("today again", "base")]
MTP = ("mtp-gemma-4-26B-A4B-it.gguf", "6326fb9f5e487aa8dcdd313a091e3c67724cb2a666ec3b7d2895b5b26d93ed1b", 461766816)
_run = V.run
def run(cmd, *a, **k):
    if "--target" in cmd and "llama-bench" in cmd:
        i = cmd.index("--target"); cmd = cmd[:i + 1] + ["llama", "llama-server"] + cmd[cmd.index("-j"):]
    return _run(cmd, *a, **k)
V.run = run


def table(sec, k, g):
    b = S.median(g["today"]); ST[sec][k] = {n: ["%.1f" % S.median(v), "%+.2f%%" % (100 * (S.median(v) / b - 1)), [round(x, 1) for x in v]] for n, v in g.items()}; log(sec, k, {n: v[:2] for n, v in ST[sec][k].items()}); summary()


def summary():
    L = ["# Tile attention kernel, 1 to 5 queries, Gemma-4-26B-A4B, gfx1151, shared runner", "void: %s" % ST["void"], "warn: %s" % ST["warn"], "", "## Time per call, us (against today)"] + ["- %s: %s" % (k, "; ".join("%s %s (%s)" % (n, v[0], v[1]) for n, v in r.items())) for k, r in ST["time"].items()]
    L += ["", "## Error against fp64, real tensors"] + ["- %s: %s" % x for x in ST["fp64"].items()] + ["", "## MTP decode after a long prompt, tok/s"] + ["- %s: %s" % (k, "; ".join("%s %s (%s) %s" % (n, *v) for n, v in r.items())) for k, r in ST["mtp"].items()] + ["", "## Calls"] + ["- %s: %s" % x for x in ST["calls"].items()]
    open(os.path.join(V.OUT, "SUMMARY.md"), "w").write("\n".join(L) + "\n"); json.dump(ST, open(os.path.join(V.OUT, "status.json"), "w"), indent=1); return L


def ops(W, bins, m, tx, dev="ROCm0", rounds=5):
    for kv in ("f16", "q8_0"):
        d = os.path.join(W, "ops.bin"); X = lambda b: os.path.join(bins[b], "fa_ref3"); rc, t = P.cap([X("base"), "dump", m, tx, kv, d, "65536", "512", "16384,32768,65536"], "real.log", P.env(bins["base"]))  # noqa: E731
        if rc:
            ST["void"].append("dump %s %s" % (kv, t[-300:])); continue
        got = collections.defaultdict(lambda: collections.defaultdict(list))
        for rd in range(rounds):
            for nq in "12345":
                for i in range(3):
                    n, b = ARMS[(i + rd) % 3]; rc, t = P.cap([X(b), "time", dev, d, "300"], "time.log", P.env(bins[b], FA_NQ=nq)); r = re.findall(r"TIME n_kv (\d+) .*?median ([\d.]+) us", t); c = P.cnt(t)
                    if rc or len(r) != 3 or not c.get("head 512 calls"):
                        ST["void"].append("time %s nq %s %s rc %s %s" % (kv, nq, n, rc, c)); return
                    for k, us in r:
                        got[int(k), int(nq)][n].append(float(us))
        for (k, nq), g in sorted(got.items()):
            table("time", "kv %s, n_kv %d, %d queries" % (kv, k, nq), g)
        for nq in ("1", "2", "4"):
            L = []
            for n, b in ARMS[:2]:
                o = os.path.join(W, "o_%s.bin" % b); rc, t = P.cap([X(b), "run", dev, d, o], "real.log", P.env(bins[b], FA_NQ=nq)); L.append("%s=%s" % (n, o))
            rc, t = P.cap([X("base"), "cmp", d] + L, "real.log", P.env(bins["base"], FA_NQ=nq, FA_NOEMU="1", FA_STRIDE="1")); g = collections.defaultdict(list)
            for y in t.splitlines():
                if y.startswith("RESULT "):
                    q = [z.strip() for z in y[7:].split("|")]; g[int(q[0].split("/")[-1]), q[1]].append([float(z.split()[-1]) for z in q[2:]])
            for (nk, an), v in sorted(g.items()):
                c = list(zip(*v)); ST["fp64"]["kv %s, n_kv %d, %s queries | %s" % (kv, nk, nq, an)] = "rms %.4f%%, worst %.3f%%" % (100 * S.median(c[3]), 100 * max(c[3]))
        os.remove(d); summary()


def mtp(W, bins, m, md, tx, rounds=3, chars=250000, port=8123):
    text = open(tx, encoding="utf-8").read()[:chars] + "<|turn>user\nWrite a detailed essay of 600 words on what the texts above have in common.<turn|>\n<|turn>model\n"; g = collections.defaultdict(list); info = {}
    for rd in range(rounds):
        for i in range(3):
            n, b = ARMS[(i + rd) % 3]; lf = open(os.path.join(V.OUT, "server_%s_%d.log" % (n.replace(" ", "_"), rd)), "w")
            p = subprocess.Popen([os.path.join(bins[b], "llama-server"), "-m", m, "-md", md, "--spec-type", "draft-mtp", "--spec-draft-n-max", "4", "-ngl", "99", "-ngld", "99", "-fa", "on", "-c", "73728", "-np", "1", "-b", "2048", "-ub", "512", "-ctk", "f16", "-ctv", "f16", "--host", "127.0.0.1", "--port", str(port), "--no-webui"], stdout=lf, stderr=subprocess.STDOUT, env=P.env(bins[b])); r = None
            try:
                for _ in range(300):
                    time.sleep(1)
                    try:
                        if json.loads(urllib.request.urlopen("http://127.0.0.1:%d/health" % port, timeout=3).read()).get("status") == "ok":
                            break
                    except Exception:  # noqa: BLE001
                        if p.poll() is not None:
                            raise RuntimeError("server ended %s" % p.returncode)
                q = urllib.request.Request("http://127.0.0.1:%d/completion" % port, data=json.dumps({"prompt": text, "n_predict": 384, "temperature": 0, "ignore_eos": True, "cache_prompt": False}).encode(), headers={"Content-Type": "application/json"}); r = json.loads(urllib.request.urlopen(q, timeout=1500).read())["timings"]
            except Exception as e:  # noqa: BLE001
                ST["void"].append("mtp %s round %d: %r" % (n, rd, e))
            p.send_signal(signal.SIGINT)
            try:
                p.wait(60)
            except subprocess.TimeoutExpired:
                p.kill()
            lf.close(); c = P.cnt(open(lf.name, errors="replace").read())
            if r:
                g[n].append(r["predicted_per_second"]); info[n] = {"prompt tokens": r["prompt_n"], "prompt tok/s": round(r["prompt_per_second"], 1), "drafted": r.get("draft_n"), "accepted": r.get("draft_n_accepted"), **c}; log("mtp", rd, n, round(r["predicted_per_second"], 2), info[n]); ST["calls"][n] = info[n]
                if not r.get("draft_n"):
                    ST["void"].append("mtp %s: nothing drafted" % n)
    if g.get("today"):
        table("mtp", "%d prompt tokens, drafts of up to 4" % info["today"]["prompt tokens"], g)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--work", required=True); ap.add_argument("--bins"); ap.add_argument("--model"); ap.add_argument("--mtp"); ap.add_argument("--rounds", type=int, default=5); a = ap.parse_args(); W = os.path.abspath(a.work); V.OUT = os.path.join(W, "out"); os.makedirs(V.OUT, exist_ok=True)
    wiki = open(os.path.join(HERE, "wiki.test.raw"), encoding="utf-8").read(); u, e, z = "<|turn>user\n", "<turn|>\n", "<|turn>model\n"; tx = os.path.join(W, "t.txt"); open(tx, "w", encoding="utf-8").write("".join("%sSummarise this text in three paragraphs.\n\n%s%s%s%s%s" % (u, wiki[9000*i:9000*i+5000], e, z, wiki[9000*i+5000:9000*i+9000], e) for i in range(140)))
    try:
        repo, rev, fs = fa.HF["g26"]; f, sha, n = fs["q4"]; R = []; m, md = a.model or os.path.join(W, "m", f), a.mtp or os.path.join(W, "m", MTP[0])
        th = threading.Thread(target=lambda: R.extend([] if a.model else [V.fetch("https://huggingface.co/%s/resolve/%s/%s" % (repo, rev, x), y, s, k) for x, y, s, k in ((f, m, sha, n), (MTP[0], md, MTP[1], MTP[2]))])); th.start()
        bins = {k: os.path.join(a.bins, k) for k in ("base", "pin")} if a.bins else P.build(W); th.join(); log("models", R)
        if not all(x[0] for x in R):
            ST["void"].append("download %s" % R)
        elif bins:
            if not a.bins:
                subprocess.call(["tar", "czf", os.path.join(V.OUT, "bins.tgz"), "-C", os.path.join(W, "bins"), "base", "pin"])
            ops(W, bins, m, tx, rounds=a.rounds); mtp(W, bins, m, md, tx)
    except Exception:  # noqa: BLE001
        ST["void"].append(traceback.format_exc()[-1500:])
    print("\n".join(summary()), flush=True); return 0


if __name__ == "__main__":
    sys.exit(main())
