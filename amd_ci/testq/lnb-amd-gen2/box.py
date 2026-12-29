"""Runs the cells of LIST (json) one after another on this card; each cell one process of arm.py. A cell whose result file is there is skipped."""
import json, os, shutil, subprocess, sys, time
H = os.path.dirname(os.path.abspath(__file__)); O = os.environ["TESTQ_OUT"]; os.makedirs(O, exist_ok = True); LOG = open(O + "/lines.txt", "a"); bad = 0
def say(*a): s = " ".join(map(str, a)); print(s[:2500], flush = True); LOG.write(s + "\n"); LOG.flush()
import torch
if not torch.cuda.is_available(): print("no card"); sys.exit(0)
say("ENV", torch.__version__, torch.cuda.get_device_name(0), subprocess.run("nvidia-smi --query-gpu=driver_version,power.limit,memory.total --format=csv,noheader", shell = True, capture_output = True, text = True).stdout.strip())
for cid, sc, arm, args, to in [c for l in sys.argv[1].split(",") for c in json.load(open(os.path.join(H, "cells.json")))[l]]:
    f = f"{O}/{cid}.json"; t = time.time(); rc = 0
    if not os.path.isfile(f):
        with open(f"{O}/{cid}.log", "w") as g:
            try: rc = subprocess.run([sys.executable, "-u", f"{H}/arm.py", sc, arm, f, *[a.replace("@RES", O) for a in args]], stdout = g, stderr = subprocess.STDOUT, timeout = to, env = {**os.environ, "UNSLOTH_COMPILE_LOCATION": f"{O}/../cc_{cid}"}).returncode
            except subprocess.TimeoutExpired: rc = -9
    try:
        d = json.load(open(f)); t_ = d.get("train") or {}; ge = d.get("gen") if isinstance(d.get("gen"), dict) else {}
        say("NUM", json.dumps(dict(id = cid, rc = rc, ok = d.get("ok"), shim = d.get("shim"), s = t_.get("sec_per_step"), gb = t_.get("peak_gb") or d.get("peak_gb"), loss = (t_.get("losses") or [None])[-3:], ev = [d.get("eval_before"), d.get("eval_after"), d.get("merged_eval")], rel = [d.get("reload_lora_rel"), d.get("merged_rel")], tok = {k: (round(v["tok_s"], 1) if isinstance(v, dict) else round(v, 4)) for k, v in ge.items()}, kinds = [l["kinds"] for l in d.get("loads", [])][:1], cache = d.get("cache"), thr = {k: d[k] for k in ("loss16", "thr6", "thr0") if k in d}, err = (d.get("error") or "")[:300], sec = round(time.time() - t))))
    except Exception as e: say("NUM", cid, rc, repr(e), open(f"{O}/{cid}.log", errors = "replace").read()[-900:]); rc = rc or 1
    bad |= rc != 0
    if not sc == "optim": shutil.rmtree(f"{O}/work/{cid}", ignore_errors = True)
shutil.rmtree(f"{O}/work", ignore_errors = True); say("=== DONE bad", int(bad)); sys.exit(int(bad))
