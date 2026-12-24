#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""run643.py WORK: do other MoE models take the released fp16 prompt kernels of RDNA3 (b13656-mix-68a3149, GGML_HIP_PROMPT_GFX11=1 and the switches of row 637) on gfx1151, and what do they gain? No patch.
Models whose expert block, weight types and shapes fit by reading the code: Qwen3.6-35B-A3B (experts as in Qwen4, heads of size 256, gated delta net), GLM-4.7-Flash and LFM2.5-24B-A2B (experts and router only), all UD-Q4_K_XL.
Arms per model, each with the launch that Studio's main plans on this machine: x, k = x with the switches, x2 = x again. Library: the released package as it is, no build.
Limits, fixed before the run: 8K and 32K prompts of k at least 1.05x of x and x2; writing at most 1% slower than x and x2 plus their own distance; KLD to the CPU at 2 x 8K at most x + the larger of 10% and |x at
1,024 - x at 512|. A model whose log does not name the expert kernel does not take it: that is a result, not a failed run.
Kernel times and checks go to CHECKS.md, speeds to SPEEDS.md. Public files only, sha256 checked, no token."""
import collections, concurrent.futures as cf, json, os, re, statistics as st, subprocess, sys, tarfile, time, traceback
import run637 as R, xe
W, O, V, log, P, void = R.W, R.O, R.V, R.log, R.P, R.void; STUDIO = "7697207f8a4cf1023321fa61f496170277f19d68"; HERE = R.HERE; ROUNDS = R.ROUNDS
REL = "https://github.com/unslothai/llama.cpp/releases/download/b13656-mix-68a3149/"
F = [(REL + "app-b13656-mix-68a3149-linux-x64-rocm-gfx1151.tar.gz", "b.tgz", "bbcdac0732b145ba6b15af879453e5ea723c6e12e5be9f1c9c7434147d162425")]
MODELS = {"qwen3.6": ("unsloth/Qwen3.6-35B-A3B-MTP-GGUF", "5bc3e238d916f48a861bac2f8a1990a0e9b7e98d", "Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf", "55983c5a75a1ab969824077b3bb3de4146e82a9234072b48ad4e8f92ad3fe9f1"),
          "glm4.7-flash": ("unsloth/GLM-4.7-Flash-GGUF", "0d32489ecb9db6d2a4fc93bd27ef01519f95474d", "GLM-4.7-Flash-UD-Q4_K_XL.gguf", "b0d4fbc1211f891b4cfbf2a497160bfe06a49412420068904d426b7a13f4ba7f"),
          "lfm2.5-24b": ("unsloth/LFM2.5-24B-A2B-GGUF", "aacc77834f6aa568c93b4dbd6d295059736be98c", "LFM2.5-24B-A2B-UD-Q4_K_XL.gguf", "a235d23638cc5549cb1ff61da7522c8a7e97f056f27093462a1e56f35aba91d8")}
KN = {"experts": "fused fp16 expert kernels on", "delta net": "gated delta net prompts in chunks", "fp32 products": "fp32 matrices up to 1,024 rows", "heads of 256": "grouped head-256 prompt attention"}
C, S, ALL = [], [], {}; step = lambda z: z["dms"] / max(1, z["dn"] - z["da"]); tps = lambda z: z["n"] / z["ms"] * 1000


def flush():
    h = lambda t: [t, "void: %s" % void, ""]
    open(O + "/CHECKS.md", "w").write("\n".join(h("# Released RDNA3 prompt kernels with other MoE models on gfx1151: checks and kernel times, no speeds here") + C) + "\n"); open(O + "/SPEEDS.md", "w").write("\n".join(h("# Released RDNA3 prompt kernels with other MoE models on gfx1151: speeds") + S) + "\n"); json.dump(ALL, open(O + "/rows.json", "w"))


def kld(bins, name, mp, taken):
    tf = os.path.join(W, "kld.txt"); open(tf, "w").write("\n\n".join(t["d16k"] for t in R.TX)); base = os.path.join(W, "base.bin"); com = ["-m", mp, "-f", tf, "-c", "8192", "--chunks", "2", "--kl-divergence-base", base, "--flash-attn", "on", "--threads", "16", "--verbosity", "4"]; K = {}
    rc = V.run([bins["x"] + "/llama-perplexity"] + com + ["-ngl", "0", "--device", "none", "-b", "1024", "-ub", "512"], "%s/kld_%s_base.log" % (O, name), env=R.env(bins, "x"), timeout=2400)
    if rc or not os.path.exists(base): C.append("- KLD: no CPU reference (rc %s)" % rc); void.append(name + " KLD"); return
    for a, ub in (("x", 1024), ("x", 512), ("k", 1024)):
        lf = "%s/kld_%s_%s_%d.log" % (O, name, a, ub); rc = V.run([bins["x"] + "/llama-perplexity"] + com + ["--kl-divergence", "-ngl", "99", "--fit", "off", "-b", "1024", "-ub", str(ub)], lf, env=R.env(bins, a), timeout=1200); m = re.findall(r"Mean\s+KLD:\s+([-\d.]+)", open(lf, errors="replace").read()); K[(a, ub)] = float(m[-1]) if m and not rc else None
    os.remove(base)
    if None in K.values(): void.append(name + " KLD arm"); C.append("- KLD: %s" % K); return
    o = K[("x", 1024)]; lim = o + max(0.1 * o, abs(o - K[("x", 512)])); C.append("- KLD to the CPU at 2 x 8K: today %.5f (%.5f at micro-batch 512), with the switches %.5f, limit %.5f: %s" % (o, K[("x", 512)], K[("k", 1024)], lim, "PASS" if K[("k", 1024)] <= lim else "FAIL"))


def model(bins, name, py, src):
    repo, rev, fn, sha = MODELS[name]; mp = P(fn); j = "%s/plan_%s.json" % (O, name); e = xe.env_for(bins["rel"]); e["PYTHONDONTWRITEBYTECODE"] = "1"; C.extend(["", "## " + name]); S.extend(["", "## " + name])
    r = subprocess.run([py, "-X", "utf8", HERE + "/studio_argv_real.py", "--studio", src + "/studio/backend", "--fakebin", bins["rel"] + "/llama-server", "--model", mp, "--ctx", "0", "--spec", "auto", "--label", name, "--out-json", j], capture_output=True, text=True, env=e, timeout=900, errors="replace"); open(j[:-5] + ".log", "w").write(r.stdout + r.stderr); d = json.load(open(j)) if r.returncode == 0 and os.path.exists(j) else {}
    if not d.get("argv"): void.append(name + ": no Studio launch"); return
    av = xe.clean(d["argv"], W + "/m"); R.PL = {"env": {k: v for k, v in (d.get("env_added") or {}).items() if k.startswith(("GGML_", "LLAMA_", "HIP_", "ROC", "HSA_"))}, "argv": ["-m", mp] + av + ([] if "--threads" in av else ["--threads", "16"]) + ([] if "--verbosity" in av else ["--verbosity", "4"])}
    C.append("- Studio plans: `%s`, environment %s" % (" ".join(av), R.PL["env"])); R.NEW = "\0never"; R.rows.clear(); K = {}; n0 = len(void)
    for a in ("x", "k"):
        tr = "%s/trace_%s_%s.json" % (W, name, a); R.start(bins, a, 0, ["pp8k"], tr); K[a] = R.kern(tr); os.replace("%s/srv_%s_prof_pp8k.log" % (O, a), "%s/srv_%s_%s_prof.log" % (O, name, a))
    if any(not z["text"] for z in R.rows): void.append(name + ": empty reply")
    t = open("%s/srv_%s_k_prof.log" % (O, name), errors="replace").read(); C.append("- compute buffers of the model: %s" % {a: re.findall(r"(ROCm0|ROCm_Host) compute buffer size = *([\d.]+) MiB", open("%s/srv_%s_%s_prof.log" % (O, name, a), errors="replace").read())[:2] for a in ("x", "k")}); taken = {k: m in t for k, m in KN.items()}; void[n0:] = [v for v in void[n0:] if "lines of the new kernel" not in v]; C.append("- kernels taken with the switches: %s" % {k: "yes" if v else "no" for k, v in taken.items()})
    drop = lambda q: {n: v for n, v in q.items() if n not in ("Barrier", "H2D", "D2H", "Fill")}; tot = {a: sum(v[1] for v in drop(q).values()) for a, q in K.items()}; C.extend(["- kernel time of an 8K prompt, ms: today %.0f, with the switches %.0f" % (tot["x"], tot["k"]), "", "| kernel | today | with the switches |", "|---|---|---|"])
    for n in sorted(set(drop(K["x"])) | set(drop(K["k"])), key=lambda n: -max(K[a].get(n, [0, 0])[1] for a in K))[:16]: C.append("| %s | %s |" % (n[:90], " | ".join("%.0f (%d)" % (K[a].get(n, [0, 0])[1], K[a].get(n, [0, 0])[0]) for a in ("x", "k"))))
    flush()
    if not taken["experts"]: S.append("does not take the expert kernel, no speeds measured"); return
    arms = ("x", "k", "x2"); R.rows.clear()
    for r in range(ROUNDS):
        for a in arms[r % 3:] + arms[:r % 3]: R.start(bins, a, r, ["new", "pp8k", "pp32k"])
    for a in arms:
        for r in range(ROUNDS):
            f = "%s/srv_%s_%s.log" % (O, a, r)
            if os.path.exists(f): os.replace(f, "%s/srv_%s_%s_%s.log" % (O, name, a, r))
    void[n0:] = [v for v in void[n0:] if "lines of the new kernel" not in v]; ALL[name] = list(R.rows); S.extend(["| cell | today | with the switches | today again | gain | today against itself |", "|---|---|---|---|---|---|"]); ok = []
    for s, n, f in (("pp8k", "8K prompt, tok/s", tps), ("pp32k", "32K prompt, tok/s", tps), ("new", "writing, new text, ms per step", step), ("pp8k", "writing after 8K, ms per step", step), ("pp32k", "writing after 32K, ms per step", step)):
        v = {a: [f(z) for z in R.rows if z["arm"] == a and z["cell"] == s] for a in arms}
        if any(len(q) != ROUNDS for q in v.values()): void.append("%s: cell %s" % (name, n)); continue
        m = {a: st.median(q) for a, q in v.items()}; g = 2 * m["k"] / (m["x"] + m["x2"]); aa = m["x2"] / m["x"]; ok.append(g >= 1.05 if "prompt" in n else g <= 1.01 + abs(aa - 1)); S.append("| %s | " % n + " | ".join("%.1f (%.1f to %.1f)" % (m[a], min(v[a]), max(v[a])) for a in arms) + " | %.3f | %.3f |" % (g, aa))
    T = {(z["cell"], z["round"], z["arm"]): z["text"] for z in R.rows}; q = [z for z in T if z[2] == "x"]; S.append("- non-empty replies %d of %d; same words as today: with the switches %d, today again %d of %d" % (sum(bool(x) for x in T.values()), len(T), sum(T[z] == T.get(z[:2] + ("k",)) for z in q), sum(T[z] == T.get(z[:2] + ("x2",)) for z in q), len(q))); S.append("- limits: " + ("all met" if len(ok) == 5 and all(ok) else "NOT all met %s" % ok))
    kld(bins, name, mp, taken); flush()


def main():
    [os.makedirs(os.path.join(W, x), exist_ok=True) for x in ("out", "m", "bins")]; hf = lambda m: "https://huggingface.co/%s/resolve/%s/%s" % m[:3]
    with cf.ThreadPoolExecutor(5) as ex:
        A = [ex.submit(V.fetch, u, P(n), s) for u, n, s in F]; B = {k: ex.submit(V.fetch, hf(m), P(m[2]), m[3]) for k, m in MODELS.items()}; cap = ex.submit(xe.capture_python, W, O)
        if not all(f.result()[0] for f in A): void.append("download"); return
        d = os.path.join(W, "bins", "rel"); tarfile.open(P("b.tgz")).extractall(d); d = [p for p, _, f in os.walk(d) if "llama-server" in f][0]; bins = {"rel": d, "x": d}; py, gpu = cap.result(); got = {k: f.result()[0] for k, f in B.items()}
    C.append("- released package b13656-mix-68a3149; ROCm torch sees the GPU: %s; Studio %s" % (gpu, STUDIO[:9])); src = os.path.join(W, "unsloth"); subprocess.run(["git", "clone", "-q", "https://github.com/unslothai/unsloth", src], check=True, timeout=1800); subprocess.run(["git", "-C", src, "checkout", "-q", STUDIO], check=True, timeout=600)
    for k in MODELS:
        if not got[k]: void.append("download " + k); continue
        try: model(bins, k, py, src)
        except Exception: void.append("%s stopped: %s" % (k, traceback.format_exc()[-500:]))
        flush()


if __name__ == "__main__":
    try: main()
    except Exception: void.append("stopped: " + traceback.format_exc()[-700:])
    finally: flush(); print(open(O + "/CHECKS.md").read(), flush=True)
