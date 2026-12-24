#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""bf372.py WORK TAG: GGML_HIP_MMQ_F16_WMMA for Gemma-4-26B UD-Q4_K_XL on gfx1151 Linux, published ROCm package. Limits, written before the run:
1 speed at micro-batch 1,120 (Studio's size with the picture file), 3 starts per arm, off / on / off again: 8K or 32K prompts at least +3%, no prompt cell below -1%.
2 writing after a prompt of fewer than 32 tokens, where neither new kernel can run: same text and time per step within 0.5% of off (or of the spread between off and off again), so the kernels do not touch single tokens.
3 accuracy against the BF16 file on the CPU, up to 32 pieces of 8,192 tokens (chat, stories, Wikipedia), micro-batch 512 and 1,120: 99% value with the switch at most 5% above, same top token at most 0.2 points lower, and the mean KLD per piece, paired with the run without the switch, not higher with 95% certainty (interval from 10,000 draws all above 0 = FAIL). The mean alone is no limit: in run 51604783429 one single position made up most of its difference.
4 first token of 48 texts of 700 to 3,000 tokens: with the switch as often the BF16 choice as without it, or at most one text less."""
import json, os, random, re, statistics as st, subprocess, sys, time, traceback, urllib.request
import on372 as A
W, O, M, SW = A.W, A.O, A.M, A.SW; void, bad, L = [], [], []; V, F, R, TXT = {}, {}, {}, {}
BF = [("gemma-4-26B-A4B-it-GGUF/resolve/%s/BF16/gemma-4-26B-A4B-it-BF16-0000%d-of-00002.gguf" % (A.GR.split("resolve/")[1].strip("/"), i), s) for i, s in ((1, "56fb42adfb78ab308cd81675bc0f6ce4d4f3d9cccfbff4e9b053713eed976374"), (2, "c79ca03db75b9a8644cf7dca80c248f4957324410547a88cfb5b0c07875516da"))]


def post(path, b):
    return json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:%d%s" % (A.PORT, path), json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=1800))


class Server:
    def __init__(s, exe, argv, env, lf):
        s.lf = os.path.join(O, lf); e = {k: v for k, v in os.environ.items() if not k.startswith(("GGML_", "LLAMA_"))}; e.update(env, LD_LIBRARY_PATH=os.path.dirname(exe)); s.p = subprocess.Popen([exe] + argv + ["--host", "127.0.0.1", "--port", str(A.PORT)], stdout=open(s.lf, "w"), stderr=subprocess.STDOUT, env=e)

    def __enter__(s):
        for _ in range(2400):
            if s.p.poll() is not None: raise RuntimeError("server exit %s: %s" % (s.p.poll(), open(s.lf, errors="replace").read()[-800:]))
            try:
                if json.load(urllib.request.urlopen("http://127.0.0.1:%d/health" % A.PORT, timeout=3)).get("status") == "ok": return s
            except Exception: pass  # noqa: BLE001
            time.sleep(0.5)
        raise RuntimeError("server not up")

    def __exit__(s, *x):
        s.p.terminate()
        try: s.p.wait(90)
        except subprocess.TimeoutExpired: s.p.kill(); s.p.wait()
        time.sleep(3)


def texts():  # 48 different texts, the length grows from 700 to 3,000 tokens (about 4 characters each)
    a = "\n\n".join(r["d16k"] for r in A.TX); return [a[i * (len(a) - 13000) // 48:][:2800 + i * 196] for i in range(48)]


def first(name): F[name] = [post("/completion", {"prompt": t, "n_predict": 1, "temperature": 0, "cache_prompt": False, "return_tokens": True})["tokens"][:1] for t in texts()]


def speed(exe):
    pl = A.PL["gemma4"]; argv = [os.path.join(M, x[1:]) if x[0] == "@" else x for x in pl["argv"]] + ["--ubatch-size", "1120"]; arms = [("off", "0"), ("on", "1"), ("off again", "0")]; q = "\n\nReply with one word."
    for r in range(3):
        for i in range(3):
            n, sw = arms[(i + r) % 3]; x, y, z = (A.TX[(r + j) % len(A.TX)] for j in (0, 2, 1)); lf = "srv_%s_%d.log" % (n.replace(" ", "_"), r)
            with Server(exe, argv, dict(pl["env"], **{SW: sw}), lf) as s:
                for k in range(3):  # first of all, nothing but short prompts so far: the kernels must not have started
                    m = A.chat("Write a long story about a %s." % ("harbour", "train", "garden")[k], 300); V.setdefault(("write ms", n), []).append(m["predicted_ms"] / max(1, m["predicted_n"] - (m.get("draft_n_accepted") or 0))); TXT.setdefault((r, k), {})[n] = m["tk"]
                    if m["prompt_n"] >= 32: void.append("short prompt has %d tokens" % m["prompt_n"])
                if A.LINE.search(open(s.lf, errors="replace").read()): bad.append("a kernel of the switch ran on a short prompt, %s %d" % (n, r))
                for c, t in (("pp8k", x["pp8k"] + q), ("pp32k", "Long reading %d.\n\n" % r + y["d16k"] + "\n\n" + x["d16k"] + q), ("pp32k2", "Second long reading %d.\n\n" % r + z["d16k"] + "\n\n" + y["d16k"] + q)): V.setdefault((c, n), []).append(A.chat(t)["prompt_per_second"])
                r == 0 and first(n); k = len(set(A.LINE.findall(open(s.lf, errors="replace").read())))
                if k != (2 if sw == "1" else 0): void.append("%s %d: %d of 2 kernels in the log" % (n, r, k))
            A.log(n, r, {c: round(v[-1], 2) for (c, a), v in V.items() if a == n})
    L.extend(["", "## Micro-batch 1,120, median of 3 starts", "| cell | off | on | off again | on against off |", "|---|---|---|---|---|"]); g = {}
    for c in ("pp8k", "pp32k", "pp32k2", "write ms"):
        b, o, a = (st.median(V[c, n]) for n in ("off", "on", "off again")); g[c] = 2 * o / (a + b) if c != "write ms" else (a + b) / 2 / o; L.append("| %s | %.2f | %.2f | %.2f | %+.2f%% |" % (c, b, o, a, 100 * (g[c] - 1)))
        if c == "write ms" and g[c] < 1 - max(0.005, abs(a / b - 1)): bad.append("writing after a short prompt")
        if c != "write ms" and g[c] < 0.99: bad.append(c)
    if max(g["pp8k"], g["pp32k"]) < 1.03: bad.append("prompt gain below 3%")
    same = [t["on"] == t["off"] for t in TXT.values()]; aa = [t["off again"] == t["off"] for t in TXT.values()]; L.append("same 300 tokens after a short prompt: on %d of %d, off again %d of %d" % (sum(same), len(same), sum(aa), len(aa)))
    if sum(same) < sum(aa): bad.append("text after a short prompt differs")


def pieces(t):  # the tool prints running means after every piece
    v = [float(m[1]) for m in re.finditer(r"^\s*\d+\s+[\d.]+ ±\s+[\d.]+\s+-?[\d.]+ ±\s+[\d.]+\s+(-?[\d.]+) ±", t, re.M)]; return [round(v[i] * (i + 1) - (v[i - 1] * i if i else 0), 6) for i in range(len(v))]


def ppl(name, tool, args, sw):
    e = {k: v for k, v in os.environ.items() if not k.startswith(("GGML_", "LLAMA_"))}; e.update({SW: sw, "LD_LIBRARY_PATH": os.path.dirname(tool), "ROCR_VISIBLE_DEVICES": "0"}); lf = os.path.join(O, "kld_%s.log" % name.replace(" ", "_")); rc = subprocess.run([tool] + args, stdout=open(lf, "w"), stderr=subprocess.STDOUT, env=e, timeout=7200).returncode; t = open(lf, errors="replace").read(); g = lambda p: (re.findall(p, t) or [None])[-1]  # noqa: E731
    r = R[name] = {"rc": rc, "mean": g(r"Mean\s+KLD:\s*(-?[\d.]+)"), "pm": g(r"Mean\s+KLD:\s*-?[\d.]+ ±\s+([\d.]+)"), "p99": g(r"99\.0%\s+KLD:\s*([\d.]+)"), "max": g(r"Maximum KLD:\s*([\d.]+)"), "top1": g(r"Same top p:\s*([\d.]+)"), "ppl": g(r"PPL\(Q\)\s*:\s*([\d.]+)") or g(r"Final estimate: PPL = ([\d.]+)"), "kernels": len(set(A.LINE.findall(t))), "pieces": pieces(t)}; A.log(name, json.dumps(r), "" if not rc else t[-1200:]); return r


def main():
    [os.makedirs(x, exist_ok=True) for x in (O, M)]
    for n, s in A.GG[:2]: A.fetch(A.HF + n, os.path.join(M, n.split("/")[-1]), s)
    exe = A.pkg(sys.argv[2], os.path.join(W, "new")); q4 = os.path.join(M, A.GG[0][0].split("/")[-1]); A.log("files ready"); speed(exe); report()
    for n, s in BF: A.fetch(A.HF + n, os.path.join(M, n.split("/")[-1]), s)
    b16 = os.path.join(M, BF[0][0].split("/")[-1]); cpu = ["-dev", "none", "-ngl", "0", "--no-op-offload", "-t", "16"]; A.log("BF16 ready")
    with Server(exe, ["-m", b16, "-c", "8192", "--parallel", "1", "-fa", "on"] + cpu, {}, "srv_bf16.log"): first("BF16")
    h = {n: sum(x == y for x, y in zip(F[n], F["BF16"])) for n in ("off", "on", "off again")}; L.extend(["", "first token as BF16 on the CPU, of 48 texts: %s; on as off: %d" % (h, sum(x == y for x, y in zip(F["on"], F["off"])))]); h["on"] < h["off"] - 1 and bad.append("first token"); report()
    tool = os.path.join(os.path.dirname(exe), "llama-perplexity"); ref = os.path.join(W, "ref.bin"); base = lambda m, ub: ["-m", m, "-fa", "on", "-f", os.path.join(A.HERE, "text.txt"), "-c", "8192", "-b", "2048", "-ub", str(ub), "--chunks", "32", "--kl-divergence-base", ref, "-lv", "4"]  # noqa: E731
    if ppl("BF16 reference", tool, base(b16, 512) + cpu, "0")["rc"]: void.append("no reference"); return
    for n, ub, sw in (("off", 512, "0"), ("on", 512, "1"), ("off ub384", 384, "0"), ("off ub1120", 1120, "0"), ("on ub1120", 1120, "1")):
        r = ppl(n, tool, base(q4, ub) + ["-ngl", "99", "--kl-divergence"], sw)
        if r["mean"] is None or r["kernels"] != (2 if sw == "1" else 0): void.append("%s: KLD %s, %d kernels" % (n, r["mean"], r["kernels"]))
    L.extend(["", "## KLD against BF16 on the CPU", "| arm | mean | +- | 99% | worst | same top token | PPL |", "|---|" + "---|" * 6] + ["| %s | %s | %s | %s | %s | %s | %s |" % (n, *(r[k] for k in ("mean", "pm", "p99", "max", "top1", "ppl"))) for n, r in R.items()])
    for o, b in (("on", "off"), ("on ub1120", "off ub1120")):
        for k in ("mean", "p99"):
            x = float(R[o][k]) / float(R[b][k]); L.append("%s, %s: %.3fx" % (o, k, x)); k == "p99" and x > 1.05 and bad.append("%s %s" % (o, k))
        d = [x - y for x, y in zip(R[o]["pieces"], R[b]["pieces"])]; rng = random.Random(1); z = sorted(sum(rng.choices(d, k=len(d))) / len(d) for _ in range(10000)) if d else [0] * 10000
        L.append("%s, mean per piece against without: %+.6f, 95%% interval %+.6f to %+.6f, higher in %d of %d pieces" % (o, sum(d) / max(1, len(d)), z[250], z[9749], sum(x > 0 for x in d), len(d))); len(d) < 24 and void.append("only %d pieces" % len(d)); z[250] > 0 and bad.append(o + " mean KLD")
        float(R[o]["top1"]) < float(R[b]["top1"]) - 0.2 and bad.append(o + " top token")
    global DONE; DONE = True


DONE = False


def report(end=False):
    T = ["# %s, Gemma-4-26B UD-Q4_K_XL, %s, gfx1151 ROCm Linux" % (SW, sys.argv[2]), "void: %s" % void] + L + ["", "VERDICT " + ("NOT COMPLETE" if not DONE or void else "FAIL: " + "; ".join(bad) if bad else "PASS")]
    open(O + "/SUMMARY.md", "w").write("\n".join(T) + "\n"); json.dump({"speed": {"%s | %s" % k: v for k, v in V.items()}, "kld": R, "first": F}, open(O + "/all.json", "w")); end and print("\n".join(T), flush=True)


if __name__ == "__main__":
    try: main()
    except Exception as x: void.append(repr(x)[:600]); traceback.print_exc()  # noqa: BLE001
    finally: report(True)
