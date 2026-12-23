#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""win785.py: unified memory in Studio's own launch on Windows gfx1151, published llama.cpp package b13559-mix-79559e3 (unslothai/llama.cpp#785).
Public inputs only: package from the release page (sha256 from its own list), unsloth/Qwen4-35B-A3B-GGUF at a pinned revision, the public unsloth repo. No token is read or sent.
Arms, one server each, greedy, 512 tokens: C = unified memory off, U = on as Studio sets it (GGML_CUDA_ENABLE_UNIFIED_MEMORY=1), G = on with recorded graphs off
(GGML_CUDA_DISABLE_GRAPHS=1, what #785 does), C2 = off again (is the text repeatable at all?)."""
import concurrent.futures as cf, hashlib, json, os, re, shutil, subprocess, sys, time
import rel, xe
from xe import log
os.environ["QB_NDEC"] = "512"; os.environ["QB_CHAT_N"] = "512"
import qbench  # noqa: E402
TAG = "b13559-mix-79559e3"; W = os.path.abspath(sys.argv[1]); O = os.path.join(W, "out"); os.makedirs(O, exist_ok=True); PORT = 18451; REP = []
UMA = "GGML_CUDA_ENABLE_UNIFIED_MEMORY"
PROBE = r'''
import json, sys
sys.path.insert(0, sys.argv[1])
from core.inference import llama_cpp as L
import torch
B = L.LlamaCppBackend; p = torch.cuda.get_device_properties(0) if torch.cuda.is_available() else None
pool, host = B._rocm_selected_pool_mib(None), B._available_system_memory_mib()
r = dict(torch=torch.__version__, hip=torch.version.hip, device=getattr(p, "name", None), arch=getattr(p, "gcnArchName", None), integrated=getattr(p, "is_integrated", None),
         torch_total_mib=(p.total_memory >> 20) if p else None, pool_mib=pool, host_available_mib=host, apu_ids=sorted(B._rocm_unified_memory_gpu_ids()))
for g in (8, 16, 24, 32, 36, 48, 64, 80, 96, 110): r["auto_on_at_%d_GiB" % g] = B._unified_memory_for_launch(None, g << 30)
try:
    import psutil; r["ram_total_mib"] = psutil.virtual_memory().total >> 20
except Exception: pass
try: r["carve_out_mib"] = (B()._igpu_dedicated_memory_bytes(None, rocm_fallback=False) or 0) >> 20
except Exception as e: r["carve_out_mib"] = repr(e)[:200]
print("PROBE " + json.dumps(r))
'''


def say(*x): log(*x); REP.append(" ".join(map(str, x))); open(os.path.join(O, "REPORT.txt"), "w", encoding="utf-8").write("\n".join(REP) + "\n")
def degen(t): g = [t[i:i + 16] for i in range(len(t) - 15)]; return round(len(set(g)) / len(g), 3) if len(t) >= 200 else None


def arm(name, d, argv, extra, R):
    lf = os.path.join(O, "srv_%s.log" % name); env = {k: v for k, v in xe.env_for(d).items() if not k.startswith(("GGML_", "LLAMA_"))}; env.update(extra); rows = []
    cmd = [os.path.join(d, "llama-server" + xe.EXE)] + argv + ["--port", str(PORT), "--host", "127.0.0.1"]; f = open(lf, "w", encoding="utf-8"); f.write("$ %s\nenv+ %s\n" % (" ".join(cmd), json.dumps(extra))); f.flush()
    p = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, env=env, cwd=d); t = time.time()
    try:
        while time.time() - t < 1200 and p.poll() is None and not qbench.health(PORT, "/health"): time.sleep(2)
        if p.poll() is not None or not qbench.health(PORT, "/health"): return {"error": "no server, rc %s" % p.poll()}
        for sc in ("d16k", "chat"):
            for r in qbench.scenario(PORT, sc, R, xe.EX): rows.append((sc, r.get("turn", 0), r["text"], r.get("draft_acc"), r.get("draft_n"), r.get("dec")))
    except Exception as e: return {"error": repr(e)[:300], "alive": p.poll() is None, "rows": len(rows)}
    finally: p.kill(); p.wait(60); f.close(); time.sleep(5)
    L = open(lf, encoding="utf-8", errors="replace").read()
    return {"texts": {"%s.%d" % r[:2]: {"md5": hashlib.md5(r[2].encode()).hexdigest()[:12], "degen": degen(r[2]), "acc": r[3], "n": r[4], "dec": r[5], "head": r[2][:300], "tail": r[2][-300:]} for r in rows},
            "managed": "allocating device memory as managed" in L, "fallback": "hipMallocManaged unsupported" in L, "fault": re.findall(r"[^\n]*(?:Memory access fault|GGML_ASSERT|hipError|failed to alloc)[^\n]*", L)[:3]}


def main():
    xe.load_shas(); n = rel.NAME["win-rocm"].format(gfx="gfx1151") % TAG; s = rel.shas(TAG); arc = os.path.join(W, "dl", n)
    with cf.ThreadPoolExecutor(6) as ex:
        fs = [ex.submit(xe.fetch, *j) for j in [(rel.REL % TAG + n, arc, s[n])] + xe.model_jobs(W, ["q4q4"], False)[0]]; cap = ex.submit(xe.capture_python, W, O)
        for f in fs: log(f.result())
        py = cap.result()[0]
    d = xe.unpack(arc, os.path.join(W, "bins", "r15")); say("package", TAG, re.findall(r"version:[^\r\n]*", xe.probe("r15", d, O))[:1])
    src = os.path.join(W, "unsloth"); subprocess.run(["git", "clone", "-q", "--depth", "1", "https://github.com/unslothai/unsloth", src], check=True, timeout=1800); be = os.path.join(src, "studio", "backend")
    say("Studio", subprocess.run(["git", "-C", src, "log", "-1", "--format=%H %cI"], capture_output=True, text=True).stdout.strip())
    e = xe.env_for(d); e["PYTHONDONTWRITEBYTECODE"] = "1"; pf = os.path.join(W, "probe_studio.py"); open(pf, "w").write(PROBE)
    r = subprocess.run([py, "-X", "utf8", pf, be], capture_output=True, text=True, env=e, timeout=900, encoding="utf-8", errors="replace"); say((re.findall(r"PROBE .*", r.stdout) or ["PROBE failed " + (r.stdout + r.stderr)[-900:]])[0])
    mp = os.path.join(W, "m", "q4q4", os.path.basename(xe.MODELS["q4q4"][0][2])); plans = {}
    for lab, x in (("auto", []), ("optin", ["--env", "UNSLOTH_ENABLE_UNIFIED_MEMORY=1"])):
        j = os.path.join(O, "sargv", lab + ".json"); os.makedirs(os.path.dirname(j), exist_ok=True)
        r = subprocess.run([py, "-X", "utf8", os.path.join(xe.HERE, "studio_argv_real.py"), "--studio", be, "--fakebin", os.path.join(d, "llama-server" + xe.EXE), "--model", mp, "--ctx", "0", "--label", lab, "--out-json", j] + x, capture_output=True, text=True, env=e, timeout=900, encoding="utf-8", errors="replace")
        open(j[:-5] + ".log", "w", encoding="utf-8").write(r.stdout + r.stderr); c = json.load(open(j, encoding="utf-8")) if os.path.exists(j) else {}
        if not c.get("argv"): say("no Studio plan", lab, (r.stdout + r.stderr)[-700:]); continue
        plans[lab] = (["-m", mp] + xe.clean(c["argv"], ""), {k: v for k, v in (c.get("env_added") or {}).items() if k.startswith(("GGML_", "LLAMA_", "HIP_", "HSA_"))}); say("Studio plan", lab, "sets", plans[lab][1], "| ctx, ub", [plans[lab][0][i + 1] for i, y in enumerate(plans[lab][0]) if y in ("-c", "--ubatch-size", "--parallel")])
    argv, env = plans.get("optin") or plans["auto"]; base = {k: v for k, v in env.items() if k != UMA}; R = json.load(open(os.path.join(xe.HERE, "prompts785.json"), encoding="utf-8"))["rounds"][0]; A = {}
    # second run: are recorded graphs really replayed on Windows (GGML_CUDA_GRAPH_DEBUG at debug verbosity), and is the case that gave nan on Linux (micro-batch 8) clean?
    def setv(v, k, x): v = list(v); i = v.index(k); v[i + 1] = x; return v
    small = setv(argv, "--ubatch-size", "8"); DBG = {"GGML_CUDA_GRAPH_DEBUG": "1"}; dbg = setv(argv, "--verbosity", "5")
    for name, av, x in (("C8", small, {}), ("U8", small, {UMA: "1"}), ("C8b", small, {}), ("CD", dbg, DBG), ("UD", dbg, {**DBG, UMA: "1"}), ("GD", dbg, {**DBG, UMA: "1", "GGML_CUDA_DISABLE_GRAPHS": "1"})):
        A[name] = arm(name, d, av, {**base, **x}, R); a = A[name]; json.dump(A, open(os.path.join(O, "arms.json"), "w", encoding="utf-8"), indent=1)
        L = open(os.path.join(O, "srv_%s.log" % name), encoding="utf-8", errors="replace").read(); g = {k: len(re.findall(k, L)) for k in ("CUDA graph warmup complete", "CUDA graph warmup reset", "CUDA Graph id", "disabling CUDA graphs", "failed to capture|not enough memory for")}
        say(name, a.get("error") or {k: (v["md5"], v["degen"], "drafts %s / %s" % (v["acc"], v["n"])) for k, v in a["texts"].items()}, "managed %s, fell back %s, faults %s" % (a.get("managed"), a.get("fallback"), a.get("fault")), "graph lines", g)
        if len(L) > 40000000: open(os.path.join(O, "srv_%s.log" % name), "w", encoding="utf-8").write(L[:20000000])
    if any("error" in a for a in A.values()): say("RESULT INCOMPLETE"); sys.exit(1)
    T = {n: {k: v["md5"] for k, v in a["texts"].items()} for n, a in A.items()}; f = lambda n, b: [k for k in T[b] if T[n].get(k) != T[b][k]]  # noqa: E731
    say("RESULT2 micro-batch 8: on differs from off", f("U8", "C8"), "| off again", f("C8b", "C8"), "|| Studio's sizes: on", f("UD", "CD"), "| on without graphs", f("GD", "CD"))
    sys.exit(0)


if __name__ == "__main__": main()
