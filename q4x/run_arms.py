"""Run arm specs sequentially, one process each. usage: run_arms.py SPECFILE OUTROOT
spec line: name | ENV=V ENV2=V2 | arm.py args"""
import os, shlex, subprocess, sys, time, json, re
spec, root = sys.argv[1], sys.argv[2]
os.makedirs(root, exist_ok=True)
HERE = os.path.dirname(os.path.abspath(__file__))
only = set(sys.argv[3].split(",")) if len(sys.argv) > 3 else None
summary = {}
if os.path.exists(os.path.join(root, "summary.json")):
    summary = json.load(open(os.path.join(root, "summary.json")))
for line in open(spec):
    line = line.strip()
    if not line or line.startswith("#"): continue
    name, envs, a = [x.strip() for x in line.split("|", 2)]
    if only and name not in only: continue
    env = dict(os.environ)
    env.setdefault("TORCH_LOGS", "graph_breaks,recompiles")
    for kv in shlex.split(envs):
        k, v = kv.split("=", 1); env[k] = v
    out = os.path.join(root, name)
    os.makedirs(out, exist_ok=True)
    env["UNSLOTH_COMPILE_LOCATION"] = os.path.join(out, "compiled_cache")
    cmd = [sys.executable, "-u", os.path.join(HERE, "arm.py"), "--name", name, "--out", out] + shlex.split(a)
    t = time.time()
    with open(os.path.join(out, "log.txt"), "w") as f:
        try:
            rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env, timeout=int(env.get("Q4X_ARM_TIMEOUT", "1500"))).returncode
        except subprocess.TimeoutExpired:
            rc = "timeout"
    txt = open(os.path.join(out, "log.txt"), errors="ignore").read()
    gb = len(re.findall(r"Graph break", txt)); rc_ = len(re.findall(r"Recompiling function", txt))
    try: r = json.load(open(os.path.join(out, "result.json")))
    except Exception: r = {}
    summary[name] = {"rc": rc, "s": round(time.time() - t), "status": r.get("status"), "err": r.get("error", "")[:300],
                     "log_graph_break_lines": gb, "log_recompile_lines": rc_,
                     "dynamo_gb": (r.get("dynamo") or {}).get("graph_break_total"),
                     "unique_graphs": ((r.get("dynamo") or {}).get("stats") or {}).get("unique_graphs"),
                     "losses": (r.get("train") or {}).get("losses"), "moved": (r.get("train") or {}).get("lora_B_moved"),
                     "calls": (r.get("train") or {}).get("layer_calls_per_step"), "logits": (r.get("train") or {}).get("logits_shapes")}
    print(name, json.dumps(summary[name], default=str), flush=True)
    json.dump(summary, open(os.path.join(root, "summary.json"), "w"), indent=1, default=str)
print("=== ALL DONE")
