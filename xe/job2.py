#!/usr/bin/env python3
"""job2.py: writing speed of the published ROCm package on Strix Halo with its small-job and dense-product switches, beside the published Vulkan package. Public models, Studio's own launches
(plan only, ROCm torch). Standard library only, no token.   python -u job2.py --work DIR --models q38|g26,q4q4 --rounds 2 --studio SHA"""
import argparse, concurrent.futures as cf, json, os, re, statistics as st, subprocess, sys
import xe
p = argparse.ArgumentParser(); p.add_argument("--work", required=True); p.add_argument("--models", required=True); p.add_argument("--rounds", type=int, default=2); p.add_argument("--studio", required=True); a = p.parse_args()
OS = "windows" if xe.WIN else "linux"; W = os.path.abspath(a.work); O = os.path.join(W, "out"); os.makedirs(O, exist_ok=True); xe.load_shas(); ms = a.models.split(",")
A = {k: v for k, v in xe.ASSETS[OS].items() if k in ("u", "uvk")}
jobs = [(u, os.path.join(W, "dl", os.path.basename(u)), s) for u, s in A.values()] + xe.model_jobs(W, ms, False)[0]
with cf.ThreadPoolExecutor(6) as ex:
    cap = ex.submit(xe.capture_python, W, O)
    for f in [ex.submit(xe.fetch, *j) for j in jobs]: xe.log(f.result())
    py, gpu = cap.result()
if not gpu: sys.exit("ROCm torch sees no graphics chip: no Studio launch")
bins = {k: xe.unpack(os.path.join(W, "dl", os.path.basename(u)), os.path.join(W, "bins", k)) for k, (u, _) in A.items()}
for k, d in bins.items():
    if not xe.has_gpu(xe.probe(k, d, O), vk=k == "uvk"): sys.exit("%s lists no graphics chip" % k)
src = os.path.join(W, "unsloth"); subprocess.run(["git", "clone", "-q", "https://github.com/unslothai/unsloth", src], check=True, timeout=1800); subprocess.run(["git", "-C", src, "checkout", "-q", a.studio], check=True)
KEEP = ("GGML_", "HIP_", "HSA_", "LLAMA_", "AMD_", "GPU_"); PV = "PATH" if xe.WIN else "LD_LIBRARY_PATH"
UN = {"GGML_HIP_MMVQ_DENSE_UNROLL": "8"}; MU = {"GGML_HIP_MMVQ_MULTI": "1"}
JO = {"GGML_CUDA_INPUT_BATCH": "1", "GGML_CUDA_INPUT_BATCH_STATS": "1", "LLAMA_RS_PENDING_FIRST": "1", "GGML_CUDA_GET_ROWS_JOIN": "1", "GGML_HIP_STEP_FUSE": "1"}
VAR = {"U": {}, "N": UN, "NM": {**UN, **MU}, "F": JO, "FN": {**JO, **UN, **MU}}
groups = []
for m in ms:
    mp = os.path.join(W, "m", m, os.path.basename(xe.MODELS[m][0][2])); files = [os.path.join(W, "m", m, os.path.basename(f[2])) for f in xe.MODELS[m][:xe.NSHARD.get(m, 1)]]; L = {}
    for t, b in (("st", "u"), ("stvk", "uvk")):
        j = os.path.join(O, "sargv", "%s_%s.json" % (m, t)); os.makedirs(os.path.dirname(j), exist_ok=True)
        r = subprocess.run([py, "-X", "utf8", os.path.join(xe.HERE, "studio_argv_real.py"), "--studio", os.path.join(src, "studio", "backend"), "--fakebin", os.path.join(bins[b], "llama-server" + xe.EXE), "--model", mp,
                            "--ctx", "0", "--spec", "auto", "--label", "%s_%s" % (m, t), "--out-json", j], capture_output=True, text=True, env=dict(xe.env_for(bins[b]), PYTHONDONTWRITEBYTECODE="1"), timeout=900,
                           encoding="utf-8", errors="replace")
        open(j[:-5] + ".log", "w", encoding="utf-8").write(r.stdout + r.stderr); c = json.load(open(j, encoding="utf-8"))
        L[t] = (b, xe.clean(c["argv"], os.path.dirname(mp)), {k: v for k, v in c["env_added"].items() if k.startswith(KEEP)})
    arms = []
    for n in ["Uvk"] + list(VAR):
        b, av, env = L["stvk" if n == "Uvk" else "st"]; x = [os.path.join(bins[b], "llama-server" + xe.EXE), "-m", files[0], "--host", "127.0.0.1", "--port", str(xe.PORT)] + av
        arms.append({"name": n, "cmd": x, "port": xe.PORT, "ready_s": 900, "extra_body": xe.EX, "env": dict(env, **VAR.get(n, {}), **{PV: os.pathsep.join([bins[b], os.environ.get(PV, "")])}), "files": files, "dropped": [],
                     "studio_warm": True})
        xe.log(m, n, " ".join(x), {k: v for k, v in arms[-1]["env"].items() if k != PV})
    groups.append({"name": m, "arms": arms, "rounds": a.rounds})
pp = os.path.join(O, "plan.json")
json.dump({"prompts": os.path.join(xe.HERE, "prompts.json"), "rounds": a.rounds, "groups": groups, "scens": ["pp8k", "d0", "d16k", "chat", "many"], "mem": "none" if xe.WIN else "amdgpu", "idle_mib": 10 ** 9},
          open(pp, "w", encoding="utf-8"), indent=1)
rc = subprocess.call([sys.executable, "-X", "utf8", "-u", os.path.join(xe.HERE, "h8bench.py"), "run", pp, os.path.join(O, "bench")]); out = []
for m in ms:
    D = os.path.join(O, "bench", m); T, P, BAD = {}, {}, {}
    for l in open(os.path.join(D, "rows.jsonl"), encoding="utf-8"):
        r = json.loads(l); s = r.get("scen")
        if r.get("status") in ("no_server", "req_error", "stale_gpu_or_port"): BAD[r["arm"]] = BAD.get(r["arm"], 0) + 1
        if r.get("status") != "ok" or not s: continue
        if s == "pp8k": P.setdefault(r["arm"], []).append(round(r.get("srv_pp") or 0))
        elif r.get("srv_dec") and r.get("srv_n", 0) > 60:
            t = T.setdefault((r["arm"], s, r["round"]), [0, 0]); t[0] += r["srv_n"] / r["srv_dec"] * 1000; t[1] += r["srv_n"] - (r.get("draft_acc") or 0)
    f = lambda n, s: [round(T[n, s, r][0] / T[n, s, r][1], 2) for r in range(a.rounds) if (n, s, r) in T]  # noqa: E731
    for n in ["Uvk"] + list(VAR):
        c = {s: f(n, s) for s in ("d0", "d16k", "chat", "many")}
        v = lambda b: [round(st.mean(f(b, s)) / st.mean(c[s]), 3) for s in c if c[s] and f(b, s)]  # noqa: E731
        x = "".join(open(os.path.join(D, q), encoding="utf-8", errors="replace").read() for q in sorted(os.listdir(D)) if re.fullmatch(r"srv_%s_r\d+\.log" % n, q))
        d = re.findall(r"#calls\(b,g,a\) = *\d+ +(\d+) .*?dur\(b,g,a\) = [\d.]+, ([\d.]+),", x)
        out.append("%s %-3s ms/step %s | PER STEP against U %s against Vulkan %s | prompts 8K %s | draft ms %s | engaged %s | input batches %s | bad %s" % (
            m, n, c, v("U"), v("Uvk"), P.get(n), round(float(d[-1][1]) / int(d[-1][0]), 2) if d else None, sorted(set(re.findall(r"GGML_HIP_(?:MMVQ|STEP)\w+[^\n]{0,40}", x)))[:4],
            (re.findall(r"\d+ input batches, \d+ inputs", x) or ["none"])[-1], BAD.get(n, 0)))
open(os.path.join(O, "SUMMARY.txt"), "w", encoding="utf-8").write("\n".join(out) + "\n"); print("\n".join(out), flush=True); print("=== JOB2 DONE rc", rc, "===", flush=True); sys.exit(rc)
