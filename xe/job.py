#!/usr/bin/env python3
"""job.py: published packages + public model, then steps.py (writing speed on a Strix Halo PC, Windows). Standard library only, no token.  python -u job.py --work DIR"""
import concurrent.futures as cf, json, os, subprocess, sys
import xe
W = os.path.abspath(sys.argv[sys.argv.index("--work") + 1]); O = os.path.join(W, "out"); os.makedirs(O, exist_ok=True); xe.load_shas()
A = {k: v for k, v in xe.ASSETS["windows"].items() if k in ("u", "uvk")}
jobs = [(u, os.path.join(W, "dl", os.path.basename(u)), s) for u, s in A.values()] + xe.model_jobs(W, ["q4q4"], False)[0]
with cf.ThreadPoolExecutor(6) as ex:
    for f in [ex.submit(xe.fetch, *j) for j in jobs]: xe.log(f.result())   # a failed download ends the job here
bins = {k: xe.unpack(os.path.join(W, "dl", os.path.basename(u)), os.path.join(W, "bins", k)) for k, (u, _) in A.items()}
for k, d in bins.items():
    if not xe.has_gpu(xe.probe(k, d, O), vk=k == "uvk"): sys.exit("%s lists no graphics chip" % k)
xe.log("rocblas path of the runner:", os.environ.get("ROCBLAS_TENSILE_LIBPATH")); os.environ.pop("ROCBLAS_TENSILE_LIBPATH", None)   # the package brings its own files, as on a user's PC
md = os.path.join(W, "m", "q4q4"); files = [os.path.join(md, os.path.basename(f[2])) for f in xe.MODELS["q4q4"][:2]]; arms = []
for n, x in json.load(open(os.path.join(xe.HERE, "studio_launches.json"), encoding="utf-8")).items():
    d = bins[x["bin"]]; env = dict(x["env"], PATH=os.pathsep.join([d, os.environ.get("PATH", "")]))
    if n == "Uvk": env["GGML_VK_KERNEL_CACHE_DIR"] = os.path.join(W, "vkcache"); os.makedirs(env["GGML_VK_KERNEL_CACHE_DIR"], exist_ok=True)
    arms.append({"name": n, "cmd": [os.path.join(d, "llama-server.exe"), "-m", files[0], "--host", "127.0.0.1", "--port", str(xe.PORT)] + x["argv"], "port": xe.PORT, "ready_s": 900,
                 "extra_body": xe.EX, "env": env, "files": files, "dropped": [], "studio_warm": True}); xe.log(n, " ".join(arms[-1]["cmd"]), {k: v for k, v in env.items() if k != "PATH"})
json.dump({"prompts": os.path.join(xe.HERE, "prompts.json"), "rounds": 2, "groups": [{"name": "q4q4", "arms": arms}], "scens": [], "mem": "none", "idle_mib": 10 ** 9}, open(os.path.join(O, "plan.json"), "w", encoding="utf-8"), indent=1)
R = os.path.join(W, "r"); os.makedirs(os.path.join(R, "w", "out"), exist_ok=True); import shutil; shutil.copy(os.path.join(O, "plan.json"), os.path.join(R, "w", "out", "plan.json")); shutil.copytree(xe.HERE, os.path.join(R, "xe"), dirs_exist_ok=True)
sys.exit(subprocess.call([sys.executable, "-X", "utf8", "-u", os.path.join(xe.HERE, "steps.py"), R, os.path.join(O, "steps")]))
