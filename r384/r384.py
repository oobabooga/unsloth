#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""r384.py: row 384, which backend should Studio pick on Windows with Strix Halo (Radeon 8060S, gfx1151): ROCm or Vulkan? One runner, published packages only, no build.
phases: blas (what crashed on December 18), bench (decode and prompt through llama-server with MTP), kld (accuracy against the CPU), judge

THRESHOLDS, written before any run (12-22)
 blas   the package as shipped must read a full-precision model (every matmul goes to rocBLAS) and give the CPU's perplexity within 0.1%. rocBLAS must be seen in its own
        trace log, else VOID. Control: the same folder without its own HIP runtime (Windows then takes the driver's copy from System32) should crash as on December 18
        (0xC0000005). If it does not, the cause given in the report is not proven. If the package as shipped fails: ROCm is out, stop.
 cells  8K and 16K prompt, decode short / after 16K / chat. A/A of both backends in every round; a cell counts if both A/A are within 3%.
 PICK ROCm only if: mean decode over both models (geometric) >= 0.99 x Vulkan and no model's decode below 0.97 x, prompts >= 1.05 x, no failed launch, and on both models
        KLD(ROCm) <= KLD(Vulkan) + |KLD(Vulkan, micro-batch 256) - KLD(Vulkan)|. Anything else: Vulkan stays. Decode decides, as in the rule Studio follows today.
"""
import argparse, hashlib, json, math, os, re, shutil, statistics as st, subprocess, sys, time, traceback, urllib.request, zipfile
HERE = os.path.dirname(os.path.abspath(__file__)); WIN = os.name == "nt"; X = ".exe" if WIN else ""; T0 = time.time(); PORT = 18431
for k in [k for k in os.environ if k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "GH_TOKEN", "GITHUB_TOKEN") or k.startswith(("LLAMA_", "GGML_", "ROCBLAS_"))]: os.environ.pop(k)
REL = "https://github.com/unslothai/llama.cpp/releases/download/b13171-mix-036ab38/app-b13171-mix-036ab38-windows-x64-%s.zip"
PK = {"HIP": (REL % "rocm-gfx1151", "f38f73d4694f337200eb9eeb9203dc3e11d55cbb143e81c57155334e3e385def", 128023716), "VK": (REL % "vulkan", "d2f37e8814f283af8f75ec906319995f8c0a18666cd93e35207f2776a6864280", 27361211)}
HF = "https://huggingface.co/%s/resolve/%s/%s"; G, GR, Q4, QR = "unsloth/gemma-4-26B-A4B-it-GGUF", "c099eb48e663fd284577b04978a94ffccb261841", "unsloth/Qwen4-35B-A3B-GGUF", "3260a77d6f04ad2a5b227b1915b6a1d148140fad"
FL = {"tiny": [(HF % ("ggml-org/test-model-stories260K", "479896ec924af6d40fd419ab8f4d1eb2101de00d", "stories260K-f32.gguf"), "270cba1bd5109f42d03350f60406024560464db173c0e387d91f0426d3bd256d", 1185376)],
      "gemma": [(HF % (G, GR, "gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf"), "ef728c8e0c337fd1067b947af006e38a9ef2419e56feced4fd29b4bf0636e30c", 17010980576), (HF % (G, GR, "mtp-gemma-4-26B-A4B-it.gguf"), "6326fb9f5e487aa8dcdd313a091e3c67724cb2a666ec3b7d2895b5b26d93ed1b", 461766816)],
      "qwen4": [(HF % (Q4, QR, "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"), "df7f699db92f4950ec820c89925eb40d912ea6a4c3f0388610b37ffe8a9421e6", 24719106144), (HF % (Q4, QR, "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf"), "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4", 11520258240)]}
ap = argparse.ArgumentParser(); ap.add_argument("--work", required=True); ap.add_argument("--phases", default="blas,bench,kld,judge"); ap.add_argument("--models", default="gemma,qwen4"); ap.add_argument("--rounds", type=int, default=3); ap.add_argument("--budget-min", type=float, default=150)
ap.add_argument("--dry-bin", help="Linux dry run on the CPU: this folder plays both packages"); ap.add_argument("--dry-model"); ap.add_argument("--dry-tiny")
a = ap.parse_args(); W = os.path.abspath(a.work); O = W + "/out"; os.makedirs(O, exist_ok=True); DRY = bool(a.dry_bin); S = {"void": [], "blas": {}, "bench": [], "kld": {}}
CELLS = ["pp8k", "pp16k", "d0", "d16k", "chat"]; ARMS = [("VK", "VK"), ("HIP", "HIP"), ("VK_aa", "VK"), ("HIP_aa", "HIP")]


def log(*x): print("[%6.0f]" % (time.time() - T0), *x, flush=True)
def save(): json.dump(S, open(O + "/r384.json", "w", encoding="utf-8"), indent=1)
def geo(v): return math.exp(sum(map(math.log, v)) / len(v)) if v else None
def left(): return a.budget_min - (time.time() - T0) / 60


def fetch(url, sha, size):
    p = os.path.join(W, "dl" if url.endswith(".zip") else "m", os.path.basename(url)); os.makedirs(os.path.dirname(p), exist_ok=True)
    if not (os.path.exists(p) and os.path.getsize(p) == size):
        for i in range(4):
            r = subprocess.run(["curl" + X, "-sSfL", "--retry", "5", "-C", "-", "-o", p, url], capture_output=True, text=True)
            if r.returncode == 0 and os.path.getsize(p) == size: break
            log("retry", os.path.basename(p), r.stderr[-200:]); time.sleep(10)
    h = hashlib.sha256(); f = open(p, "rb")
    for b in iter(lambda: f.read(1 << 24), b""): h.update(b)
    if h.hexdigest() != sha: raise RuntimeError("checksum of " + p)
    log("have", os.path.basename(p)); return p


def packs():
    if DRY: return {"HIP": a.dry_bin, "VK": a.dry_bin}
    r = {}
    for k, v in PK.items():
        z = fetch(*v); d = os.path.join(W, "bins", k); shutil.rmtree(d, ignore_errors=True); zipfile.ZipFile(z).extractall(d); r[k] = next(p for p, _, f in os.walk(d) if "llama-server.exe" in f)
    return r


def env(d, **kw):   # as Studio starts it: the package folder first. The runtime next to the .exe wins over System32, a runtime that is only on PATH does not
    e = dict(os.environ, **kw); e.pop("HIP_PATH", None)
    if WIN: e["PATH"] = d + ";" + e["PATH"]
    else: e["LD_LIBRARY_PATH"] = d
    return e


def tool(d, exe, args, lf, timeout=3600, **kw):
    try: r = subprocess.run([os.path.join(d, exe + X)] + args, capture_output=True, text=True, encoding="utf-8", errors="replace", env=env(d, **kw), timeout=timeout, cwd=d); rc, t = r.returncode & 0xFFFFFFFF, r.stdout + r.stderr
    except subprocess.TimeoutExpired as x: rc, t = "timeout", str(x.stdout)[-2000:]
    open(os.path.join(O, lf), "a", encoding="utf-8").write("$ %s %s\n%s\nrc %s\n" % (exe, " ".join(args), t, rc)); return rc, t


def dev(k): return [] if DRY else ["-ngl", "99"] if k != "CPU" else ["-dev", "none", "-ngl", "0", "--no-op-offload"]
def ppl(t): m = re.search(r"Final estimate: PPL = ([\d.]+)", t); return float(m.group(1)) if m else None


def blas(P):
    m = a.dry_tiny if DRY else fetch(*FL["tiny"][0]); tx = W + "/tiny.txt"; open(tx, "w", encoding="utf-8", newline="\n").write(open(os.path.join(HERE, "wiki.test.raw"), encoding="utf-8").read()[20000:32000])
    args = ["-m", m, "-f", tx, "-c", "256", "-b", "256", "-ub", "256", "--chunks", "4", "-fa", "off"]; B = S["blas"]; d = P["HIP"]; nod = W + "/bins/HIP_no_runtime"
    rc, t = tool(P["VK"], "llama-perplexity", args + dev("CPU"), "blas.log"); B["cpu"] = [rc, ppl(t)]
    tr = O + "/rocblas_trace.txt"; rc, t = tool(d, "llama-perplexity", args + dev("HIP"), "blas.log", ROCBLAS_LAYER="1", ROCBLAS_LOG_TRACE_PATH=tr); calls = open(tr, errors="replace").read() if os.path.exists(tr) else ""
    B["as shipped"] = [rc, ppl(t)]; B["rocblas calls"] = {k: len(re.findall(r"^rocblas_" + k, calls, re.M)) for k in ("sgemm", "gemm_ex", "gemm_strided_batched_ex", "sgemv")}; B["trace lines"] = calls.count("\n")
    if os.path.exists(tr): open(tr, "w").write(calls[:20000])
    if not DRY:
        shutil.rmtree(nod, ignore_errors=True); shutil.copytree(d, nod); [os.remove(os.path.join(nod, x)) for x in ("amdhip64_7.dll", "rocm_kpack.dll", "amd_comgr.dll") if os.path.exists(os.path.join(nod, x))]
        rc, t = tool(nod, "llama-perplexity", args + dev("HIP"), "blas.log"); B["control: driver's runtime from System32"] = [hex(rc) if isinstance(rc, int) else rc, ppl(t)]; shutil.rmtree(nod, ignore_errors=True)
        empty = W + "/no_kernels"; os.makedirs(empty, exist_ok=True); rc, t = tool(d, "llama-perplexity", args + dev("HIP"), "blas.log", ROCBLAS_TENSILE_LIBPATH=empty); B["kernel folder of another HIP SDK (ROCBLAS_TENSILE_LIBPATH, as Studio sets it when HIP_PATH exists)"] = [hex(rc) if isinstance(rc, int) else rc, ppl(t)]
        s32 = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "amdhip64_7.dll"); B["System32 runtime"] = os.path.getsize(s32) if os.path.exists(s32) else None; B["HIP_PATH on this machine"] = os.environ.get("HIP_PATH")
    c, h = B["cpu"], B["as shipped"]; B["ok"] = c[0] == 0 and h[0] == 0 and bool(c[1] and h[1]) and abs(h[1] / c[1] - 1) <= 0.001; DRY or B["trace lines"] or S["void"].append("blas: rocBLAS never seen in its trace")
    log("BLAS", json.dumps(B)); save(); return B["ok"]


def http(path, body=None, t=1200):
    r = urllib.request.Request("http://127.0.0.1:%d%s" % (PORT, path), data=json.dumps(body).encode() if body is not None else None, headers={"Content-Type": "application/json"}); return json.loads(urllib.request.urlopen(r, timeout=t).read().decode("utf-8", "replace"))


def ask(msgs, n):
    j = http("/v1/chat/completions", {"messages": msgs, "max_tokens": n, "temperature": 0, "seed": 1, "stream": False, "chat_template_kwargs": {"enable_thinking": False}}); t = j["timings"]; x = j["choices"][0]["message"].get("content") or ""
    return {"pp": t.get("prompt_per_second"), "np": t.get("prompt_n"), "dec": t.get("predicted_per_second"), "n": t.get("predicted_n"), "dn": t.get("draft_n"), "da": t.get("draft_n_accepted"), "text": x}


def bench(P, model, files):
    wiki = open(os.path.join(HERE, "wiki.test.raw"), encoding="utf-8").read(); L = 700 if DRY else 1; cut = lambda i, n: wiki[60000 * i:60000 * i + (n * 4) // L]  # noqa: E731
    for r in range(a.rounds):
        for name, k in ARMS[r % 4:] + ARMS[:r % 4]:
            if left() < 25: S["void"].append("time: %s %s round %d not run" % (model, name, r)); save(); continue
            d = P[k]; lf = open("%s/srv_%s_%s_r%d.log" % (O, model, name, r), "w", encoding="utf-8", errors="replace"); t = time.time()
            c = [os.path.join(d, "llama-server" + X), "-m", files[0], "--host", "127.0.0.1", "--port", str(PORT), "--parallel", "1", "-fa", "on", "-c", "2048" if DRY else "40960", "-b", "2048", "-ub", "512", "--threads", "2" if DRY else "8", "--jinja", "--fit", "off", "--load-mode", "none", "--verbosity", "4"] + dev(k)
            if not DRY: c += ["--spec-type", "draft-mtp", "--spec-draft-n-max", "2"] + (["-md", files[1], "-ngld", "99"] if model == "gemma" else [])
            p = subprocess.Popen(c, stdout=lf, stderr=subprocess.STDOUT, env=env(d), cwd=d); ok = False
            while time.time() - t < 900 and p.poll() is None:
                try: ok = http("/health", t=5).get("status") == "ok"
                except Exception: ok = False  # noqa: BLE001
                if ok: break
                time.sleep(1)
            row = {"model": model, "arm": name, "round": r, "load_s": round(time.time() - t, 1), "ok": ok}
            try:
                if ok:
                    ask([{"role": "user", "content": cut(20, 8192) + "\n\nReply with one word."}], 1)   # the first long prompt after a start is never measured
                    e = ask([{"role": "user", "content": cut(r, 8192) + "\n\nReply with one word."}], 1); row["pp8k"] = e["pp"]
                    e = ask([{"role": "user", "content": "Write an original story of about 600 words about %s." % ["a lighthouse keeper", "two rival bakers", "an engineer who restores clocks"][r % 3]}], 256); row["d0"] = e["dec"]; row["t_d0"] = e["text"]; row["acc_d0"] = [e["da"], e["dn"]]
                    e = ask([{"role": "user", "content": cut(4 + r, 16384) + "\n\nWrite an original story about a mountain village. Do not quote the text above."}], 192); row["pp16k"] = e["pp"]; row["d16k"] = e["dec"]; row["np16k"] = e["np"]; row["acc_d16k"] = [e["da"], e["dn"]]
                    h, v = [], []
                    for q in ("Explain how a hash map handles collisions, with a short Python example.", "Now make the example thread safe and explain the cost.", "Summarize the trade-offs in five bullet points."):
                        h.append({"role": "user", "content": q}); e = ask(h, 160); h.append({"role": "assistant", "content": e["text"]}); v.append(e["dec"])
                    row["chat"] = st.median(v)
            except Exception as x: row["ok"] = False; row["error"] = str(x)[:300]  # noqa: BLE001
            p.terminate()
            try: p.wait(60)
            except subprocess.TimeoutExpired: p.kill(); p.wait()
            lf.close(); txt = open(lf.name, encoding="utf-8", errors="replace").read(); row["devices"] = sorted(set(re.findall(r"\b(ROCm0|Vulkan0|CPU)\b", txt)))[:3]; row["draft"] = len(re.findall(r"#gen drafts|draft acceptance", txt)); row["rc"] = p.returncode
            if not DRY and ("ROCm0" if k == "HIP" else "Vulkan0") not in row["devices"]: row["ok"] = False; S["void"].append("%s ran on %s" % (name, row["devices"]))
            S["bench"].append(row); save(); log(model, name, "round", r, " ".join("%s %s" % (c_, round(row[c_], 1)) for c_ in CELLS if row.get(c_)), "" if row["ok"] else "FAILED " + row.get("error", ""))


def kld(P, model, files):
    f = W + "/kld.txt"; open(f, "w", encoding="utf-8", newline="\n").write(open(os.path.join(HERE, "wiki.test.raw"), encoding="utf-8").read()[300000:900000 if not DRY else 330000]); ref = W + "/ref.bin"
    base = ["-m", files[0], "-f", f, "-fa", "on", "-c", "256" if DRY else "8192", "-b", "2048", "--chunks", "2", "--kl-divergence-base", ref]; R = S["kld"].setdefault(model, {})
    rc, t = tool(P["VK"], "llama-perplexity", base + ["-ub", "512", "-t", "16"] + dev("CPU"), "kld.log", 5400); R["reference rc"] = rc
    for n, k, ub in (("VK", "VK", "512"), ("HIP", "HIP", "512"), ("VK ub256", "VK", "256")):
        rc, t = tool(P[k], "llama-perplexity", base + ["-ub", ub, "--kl-divergence"] + dev(k), "kld.log", 3600); g = lambda p: (re.findall(p, t) or [None])[-1]  # noqa: E731
        R[n] = {"rc": rc, "mean": float(g(r"Mean\s+KLD:\s*(-?[\d.]+)") or "nan"), "max": g(r"Maximum KLD:\s*([\d.]+)"), "top1": g(r"Same top p:\s*([\d.]+)")}; log("KLD", model, n, R[n]); save()
    os.path.exists(ref) and os.remove(ref)


def judge(s=None):
    s = s or S; V = {}; rows = s["bench"]; dec, pr, ok, kl = [], [], all(r["ok"] for r in rows) and bool(rows), []
    for m in sorted({r["model"] for r in rows}):
        g = lambda n, c: st.median([r[c] for r in rows if r["model"] == m and r["arm"] == n and r.get(c)] or [0])  # noqa: E731
        c = {}
        for x in CELLS:
            v, h, v2, h2 = g("VK", x), g("HIP", x), g("VK_aa", x), g("HIP_aa", x)
            if min(v, h, v2, h2) > 0: c[x] = {"vulkan": round(v, 1), "rocm": round(h, 1), "ratio": round(math.sqrt(h * h2 / (v * v2)), 4), "aa": [round(v2 / v - 1, 4), round(h2 / h - 1, 4)]}
        use = {x: y["ratio"] for x, y in c.items() if max(map(abs, y["aa"])) <= 0.03}; D = [use[x] for x in ("d0", "d16k", "chat") if x in use]; Pp = [use[x] for x in ("pp8k", "pp16k") if x in use]
        k = s["kld"].get(m, {}); kok = all(x in k and k[x]["mean"] == k[x]["mean"] for x in ("VK", "HIP", "VK ub256")) and k["HIP"]["mean"] <= k["VK"]["mean"] + abs(k["VK ub256"]["mean"] - k["VK"]["mean"])
        V[m] = {"cells": c, "decode": geo(D), "prompt": geo(Pp), "kld": k, "kld ok": kok}; dec.append(geo(D)); pr.append(geo(Pp)); kl.append(kok)
    if s["void"] or not s["blas"].get("ok") or None in dec or None in pr or not dec: v = "UNDECIDED, Vulkan stays: " + ("; ".join(s["void"]) or ("rocBLAS test failed" if not s["blas"].get("ok") else "noise or missing cells"))
    else: v = "PICK ROCm" if ok and geo(dec) >= 0.99 and min(dec) >= 0.97 and geo(pr) >= 1.05 and all(kl) else "KEEP Vulkan"
    V["verdict"] = v; json.dump(V, open(O + "/verdict.json", "w"), indent=1); log("VERDICT", v)
    L = ["# Row 384: ROCm or Vulkan on Windows, gfx1151", "", "**%s**" % v, "", "| model | cell | Vulkan | ROCm | ROCm / Vulkan | A/A Vulkan, ROCm |", "|---|---|---|---|---|---|"] + ["| %s | %s | %.1f | %.1f | %.3f | %+.1f%%, %+.1f%% |" % (m, x, y["vulkan"], y["rocm"], y["ratio"], 100 * y["aa"][0], 100 * y["aa"][1]) for m in V if m != "verdict" for x, y in V[m]["cells"].items()]
    L += ["", "KLD against the CPU: " + json.dumps(s["kld"]), "", "rocBLAS: " + json.dumps(s["blas"]), "", "void: " + json.dumps(s["void"])]; open(O + "/SUMMARY.md", "w", encoding="utf-8").write("\n".join(L) + "\n"); return v


def main():
    ph = a.phases.split(",")
    try:
        P = packs(); go = blas(P) if "blas" in ph else True
        if go:
            for m in a.models.split(","):
                F = [a.dry_model] if DRY else [fetch(*x) for x in FL[m]]; "bench" in ph and bench(P, m, F); "kld" in ph and left() > 12 and kld(P, m, F)
                for x in ([] if DRY else F): os.remove(x)
    except Exception: S["void"].append(traceback.format_exc()[-1200:]); log(S["void"][-1])  # noqa: BLE001
    save(); judge(); return 0


if __name__ == "__main__": sys.exit(main())
