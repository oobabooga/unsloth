#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""pub638.py WORK: Inkling 2 on a Strix Halo as Studio launches it with the public b13683-mix-ca6b126: today's Studio (P, P2) and Studio with studio.patch (N), which turns the new ROCm prompt kernels on.
Each launch line and its environment come from Studio itself, planned on this machine against this package.
Fixed before the run:
  PLAN   P has none of the two new switches, N has all five; N keeps slots, drafter and prompt step of P and has at least its context
  RUN    every server starts and answers; the log of N shows both kernels in every start, the log of P none
  SPEED  Inkling-2-Mini UD-Q4_K_XL, 3 rounds, fresh server, order rotated, medians, server clock: prompts at least 1.5x at 8K and 1.8x at 32K; writing, time per step, at most 1% + a slower (a = P2 against P)
         VOID when P2 is off by more than 3% in a prompt cell
Forecast: 2.0x at 8K, 2.5x at 32K, writing level.
Public files only, sha256 checked, no token."""
import concurrent.futures as cf, json, os, re, statistics as st, subprocess, sys, traceback
import xe, vks as V
HERE = os.path.dirname(os.path.abspath(__file__)); W = os.path.abspath(sys.argv[1]); O = V.OUT = os.path.join(W, "out"); log = xe.log
ROUNDS = 3; STUDIO = "015afb617e5ed2d8e6416cae1ecc3021a5ae388c"; TAG = "b13683-mix-ca6b126"; m = "ink"; name = "Inkling-2-Mini-UD-Q4_K_XL.gguf"
PKG = ("app-%s-linux-x64-rocm-gfx1151.tar.gz" % TAG, "4c7122ac6ef56267201a2665cddcc64281482f2fda4aceac1af5b63056a8e1bd")
SW = ("GGML_HIP_FA_128_BANDED", "GGML_HIP_MOE_FFN_SITU", "GGML_HIP_PROMPT_GFX11", "GGML_HIP_MM_F32_WMMA", "LLAMA_INKLING_BANDED_CAUSAL_SEQS"); MK = ("relative bias, 3 heads per block", "expert kernels on (GGML_HIP_MOE_FFN_SITU")
NM = ("P", "N", "P2"); SC = (("pp8k", "8K prompt, tok/s"), ("pp32k", "32K prompt, tok/s"), ("d0", "new text, ms per step"), ("d16k", "after 16K, ms per step"))
void, bad, C, S = [], [], [], []; dl = lambda n: os.path.join(W, "dl", n)
val = lambda a, *n: next((a[a.index(k) + 1] for k in n if k in a), "-")


def plan(py, bins, src, n):
    mp = os.path.join(W, "m", m, name); j = "%s/studio_plan_%s.json" % (O, n); e = xe.env_for(bins); e["PYTHONDONTWRITEBYTECODE"] = "1"
    r = subprocess.run([py, "-X", "utf8", HERE + "/studio_argv_real.py", "--studio", src + "/studio/backend", "--fakebin", bins + "/llama-server", "--model", mp, "--ctx", "0", "--spec", "auto", "--label", n, "--out-json", j], capture_output=True, text=True, env=e, timeout=900, errors="replace")
    open("%s/studio_plan_%s.log" % (O, n), "w").write(r.stdout + r.stderr); rj = json.load(open(j)) if r.returncode == 0 and os.path.exists(j) else {}
    if not rj.get("argv"): void.append(n + ": no Studio launch"); return None
    argv = xe.clean(rj["argv"], os.path.dirname(mp)); env = {k: v for k, v in (rj.get("env_added") or {}).items() if k.startswith(("GGML_", "HIP_", "HSA_", "ROC", "LLAMA_", "AMD_", "GPU_")) and k != "LLAMA_SERVER_PATH"}
    C.append("- %s, Studio plans: `%s`, environment %s" % (n, " ".join(x if "/" not in x else os.path.basename(x) for x in argv), env)); flush(); return argv, env


def main():
    xe.load_shas(); [os.makedirs(os.path.join(W, x), exist_ok=True) for x in ("out", "dl", "bins")]; mj, _ = xe.model_jobs(W, [m], False)
    with cf.ThreadPoolExecutor(4) as ex:
        p = ex.submit(V.fetch, "https://github.com/unslothai/llama.cpp/releases/download/%s/%s" % (TAG, PKG[0]), dl(PKG[0]), PKG[1]); M = [ex.submit(xe.fetch, *j) for j in mj]; cap = ex.submit(xe.capture_python, W, O)
        if not p.result()[0]: void.append("download"); return
        for f in M: log(f.result())
        py, gpu = cap.result()
    bins = xe.unpack(dl(PKG[0]), os.path.join(W, "bins", "u"))
    if not xe.has_gpu(xe.probe("u", bins, O)): void.append("the package sees no GPU"); return
    a, b = os.path.join(W, "unsloth"), os.path.join(W, "unsloth_new")
    subprocess.run(["git", "clone", "-q", "--filter=blob:none", "--no-checkout", "https://github.com/unslothai/unsloth", a], check=True, timeout=1800)
    subprocess.run(["git", "-C", a, "checkout", "-q", STUDIO], check=True, timeout=900); subprocess.run(["git", "-C", a, "worktree", "add", "-q", "--detach", b, STUDIO], check=True, timeout=900); subprocess.run(["git", "-C", b, "apply", HERE + "/studio.patch"], check=True)
    C.append("- Studio %s, ROCm torch sees the GPU: %s" % (STUDIO[:9], gpu)); p, n = plan(py, bins, a, "today"), plan(py, bins, b, "patch")
    if not (p and n): return
    q = {k: tuple(val(x[0], *f) for f in (("-c", "--ctx-size"), ("--parallel",), ("--ubatch-size", "-ub"), ("--spec-type",), ("--model-draft", "-md"))) for k, x in (("P", p), ("N", n))}; C.append("- context, slots, prompt step, drafter: today %s, patch %s" % (q["P"][:4], q["N"][:4]))
    if [k for k in SW[:2] + SW[4:] if k in p[1]]: void.append("today's Studio sets a new switch")
    if [k for k in SW if n[1].get(k) != "1"]: bad.append("the patch leaves out %s" % [k for k in SW if n[1].get(k) != "1"])
    if q["N"][1:] != q["P"][1:] or int(q["N"][0]) < int(q["P"][0]): bad.append("the plan loses something")
    mp = os.path.join(W, "m", m, name); th = lambda v: v if "--threads" in v else v + ["--threads", "16"]
    arm = lambda k, x: {"name": k, "cmd": [bins + "/llama-server", "-m", mp, "--host", "127.0.0.1", "--port", str(xe.PORT)] + th(x[0]), "port": xe.PORT, "ready_s": 1200, "extra_body": xe.EX, "env": dict(x[1], LD_LIBRARY_PATH=bins), "files": [mp], "studio_warm": True}
    pp = O + "/plan.json"; json.dump({"prompts": HERE + "/prompts.json", "rounds": ROUNDS, "groups": [{"name": m, "arms": [arm("P", p), arm("N", n), arm("P2", p)]}], "scens": [s for s, _ in SC], "mem": "amdgpu", "idle_mib": 10**9}, open(pp, "w"), indent=1); flush()
    log("bench rc", subprocess.call([sys.executable, "-X", "utf8", "-u", HERE + "/h8bench.py", "run", pp, O + "/bench"])); judge(O + "/bench/" + m)


def judge(d):
    R = [json.loads(l) for l in open(d + "/rows.jsonl")]; ok = [r for r in R if r["status"] == "ok"]; err = [r for r in R if r["status"] not in ("ok", "peak")]
    if err: bad.append("%d failed requests or starts: %s" % (len(err), sorted({(r["arm"], r["status"]) for r in err})))
    for a in NM:
        for r in range(ROUNDS):
            t = open("%s/srv_%s_r%d.log" % (d, a, r), errors="replace").read(); mk = [x in t for x in MK]
            if mk != [a == "N"] * 2: bad.append("%s round %d: kernels %s" % (a, r, mk))
            if not r: S.append("- %s: %s, compute buffers %s, peak %s MiB" % (a, re.findall(r"n_ctx += *\d+", t)[:1], [(x, float(y)) for x, y in re.findall(r"(ROCm0|ROCm_Host) compute buffer size = *([\d.]+) MiB", t)][:2], max([x.get("vram_mib") or 0 for x in R if x["status"] == "peak" and x["arm"] == a] or [0])))
    f = lambda s, r: r.get("srv_pp") if s.startswith("pp") else 1000 * r["srv_n"] / r["srv_dec"] / max(1, r["srv_n"] - (r.get("draft_acc") or 0))
    S.extend(["", "| median (range) | today P | today again P2 | patch N | P2 / P | N / P |", "|---|---|---|---|---|---|"])
    for s, n in SC:
        v = {a: [f(s, r) for r in ok if r["scen"] == s and r["arm"] == a] for a in NM}
        if any(len(x) < ROUNDS for x in v.values()): void.append("cell " + s); continue
        q = {a: st.median(x) for a, x in v.items()}; k, g = q["P2"] / q["P"], q["N"] / q["P"]; S.append("| %s | " % n + " | ".join("%.1f (%.1f to %.1f)" % (q[x], min(v[x]), max(v[x])) for x in ("P", "P2", "N")) + " | %.3f | %.3f |" % (k, g))
        if s.startswith("pp"):
            if abs(k - 1) > 0.03: void.append("%s: P2 / P %.3f" % (s, k))
            if g < {"pp8k": 1.5, "pp32k": 1.8}[s]: bad.append("%s %.3f of today" % (s, g))
        elif g > 1.01 + abs(k - 1): bad.append("%s %.3f of today's time" % (s, g))


def flush():
    v = "VOID" if void else "FAIL" if bad else "PASS"
    open(O + "/CHECKS.md", "w").write("\n".join(["# Inkling 2 as Studio launches it, public %s, gfx1151" % TAG, "void: %s" % void, "failed: %s" % bad, "VERDICT %s" % v, ""] + C + [""] + S) + "\n")


if __name__ == "__main__":
    try: main()
    except Exception: void.append("stopped: " + traceback.format_exc()[-900:])
    finally: flush(); print(open(O + "/CHECKS.md").read(), flush=True)
