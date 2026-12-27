#!/usr/bin/env python3
"""Load time of an image model beside another program that holds part of the card (Linux, ROCm), base against head."""
import argparse, json, os, re, secrets, signal, socket, subprocess, sys, time, traceback
from pathlib import Path
H = Path(__file__).resolve().parent / "r31x"; sys.path.insert(0, str(H)); import hubpin
p = argparse.ArgumentParser(); p.add_argument("--state", default = "head"); p.add_argument("--checkout"); p.add_argument("--out", default = "out/obs.json"); p.add_argument("--gib", type = float, default = 16)
a, _ = p.parse_known_args(); out = Path(a.out).resolve(); out.parent.mkdir(parents = True, exist_ok = True); T0 = time.time(); r = {"state": a.state, "runs": []}
tmp = Path(os.environ.get("RUNNER_TEMP") or "/tmp") / "r31x"; tmp.mkdir(parents = True, exist_ok = True); pw = "r31x-" + secrets.token_hex(8)
env = {k: v for k, v in os.environ.items() if "TOKEN" not in k and "API_KEY" not in k}
env.update(HF_HOME = str(tmp / "hf"), HF_HUB_CACHE = str(tmp / "hf/hub"), HF_XET_CACHE = str(tmp / "hf/xet"), HF_ASSETS_CACHE = str(tmp / "hf/assets"), HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", PYTHONUNBUFFERED = "1", UNSLOTH_DISABLE_AUTO_UPDATES = "1")
env["R31X_DISCRETE"] = "1"; os.environ.update({k: env[k] for k in ("HF_HOME", "HF_HUB_CACHE")}); save = lambda: out.write_text(json.dumps(r, indent = 1), encoding = "utf-8")
be = Path(a.checkout).resolve() / "studio/backend"
HOOK = '''

import os as _r31x_os
if _r31x_os.environ.get("R31X_DISCRETE"):  # the reading of a card with memory of its own
    import dataclasses as _r31x_dc
    _r31x_snap = snapshot_device_memory
    def snapshot_device_memory(target): return _r31x_dc.replace(_r31x_snap(target), memory_kind = "discrete_vram")

_r31x_settle = settled_snapshot_device_memory
def settled_snapshot_device_memory(*a, **k):
    import time as _t
    t = _t.monotonic(); m = _r31x_settle(*a, **k)
    print("R31X settle %.2f s free %s total %s kind %s" % (_t.monotonic() - t, m.free_mib, m.total_mib, m.memory_kind), flush = True)
    return m
'''
HOLD = '''
import sys, time, torch
n = int(float(sys.argv[1]) * 4); keep = [torch.zeros(256 << 20, dtype = torch.uint8, device = "cuda") for _ in range(n)]
torch.cuda.synchronize(); print("HELD", torch.cuda.memory_allocated() >> 20, flush = True); time.sleep(int(sys.argv[2]))
'''
DIRECT = '''
import json, os, subprocess, sys, time, types
sys.path.insert(0, ".")
import torch
import core.inference.diffusion_memory as dm
torch.zeros(1, device = "cuda"); T = types.SimpleNamespace(device = "cuda", backend = "rocm"); o = {}
def look(name):
    t = time.monotonic(); m = dm._r31x_settle(T); o[name] = {"s": round(time.monotonic() - t, 2), "free": m.free_mib, "total": m.total_mib, "kind": m.memory_kind}
    try:
        from utils.hardware import gpu_holders as g
        o[name]["held"] = {str(k): v >> 20 for k, v in g._amd_holders(torch.cuda.get_device_properties(0)).items()}; o[name]["me"] = os.getpid()
    except ImportError: pass
look("before"); q = subprocess.Popen([sys.executable, sys.argv[1], sys.argv[2], "600"], stdout = subprocess.PIPE, text = True, start_new_session = True); o["child"] = q.stdout.readline().strip(); look("own_child")
q.kill(); look("own_child_killed"); q.wait(); look("own_child_gone")
print("DIRECT " + json.dumps(o), flush = True)
'''
def stop(srv):
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try: os.killpg(srv.pid, sig); srv.wait(60); return
        except Exception: pass
def hold(gib):
    q = subprocess.Popen([sys.executable, str(tmp / "hold.py"), str(gib), "3000"], stdout = subprocess.PIPE, text = True, env = env, start_new_session = True); return q, q.stdout.readline().strip()
try:
    f = be / "core/inference/diffusion_memory.py"; t = f.read_text(encoding = "utf-8")
    if "_r31x_settle" not in t: f.write_text(t + HOOK, encoding = "utf-8")
    (tmp / "hold.py").write_text(HOLD); (tmp / "direct.py").write_text(DIRECT)
    def direct(tag):
        x = subprocess.run([sys.executable, str(tmp / "direct.py"), str(tmp / "hold.py"), str(a.gib)], cwd = be, env = dict(env, PYTHONPATH = str(be)), capture_output = True, text = True, timeout = 400); m = re.search(r"^DIRECT (.*)$", x.stdout, re.M)
        r[f"direct_{tag}"] = json.loads(m[1]) if m else {"error": x.stderr[-1500:]}; print(tag, json.dumps(r[f"direct_{tag}"]), flush = True); save()
    direct("alone"); q, says = hold(a.gib); r["holder"] = says; print("holder", says, flush = True); direct("beside")
    from studio_client import StudioClient
    with socket.socket() as s: s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    uh = tmp / f"user_{a.state}"; (uh / "studio").mkdir(parents = True, exist_ok = True); lp = tmp / f"server_{a.state}.log"
    srv = subprocess.Popen([sys.executable, "run.py", "--api-only", "--host", "127.0.0.1", "--port", str(port)], cwd = be, env = dict(env, HF_ENDPOINT = hubpin.start(), PYTHONPATH = str(be), HOME = str(uh), UNSLOTH_STUDIO_HOME = str(uh / "studio"), UNSLOTH_STUDIO_PASSWORD = pw), stdout = open(lp, "w"), stderr = subprocess.STDOUT, start_new_session = True)
    try:
        c = StudioClient(f"http://127.0.0.1:{port}", username = "unsloth", password = pw, timeout = 3000)
        for _ in range(1200):
            if srv.poll() is not None: raise RuntimeError(f"server exited {srv.returncode}")
            try: c.health(); break
            except Exception: time.sleep(0.25)
        c.login()
        # The first load downloads and is not counted; then beside the holder, then on the free card.
        P_, Q_ = {}, {"transformer_quant": "int8"}
        for i, (beside, more) in enumerate(((True, P_), (True, Q_), (True, P_), (True, P_), (True, P_), (True, Q_), (True, Q_), (True, Q_), (False, P_), (False, P_), (False, Q_), (False, Q_))):
            if not beside and q.poll() is None: stop(q); time.sleep(4)
            t = time.time(); print("R31X load", i, flush = True); c.images_load("unsloth/FLUX.2-klein-4B", model_kind = "pipeline", timeout = 2400, poll = 0.1, **more); x = {"i": i, "beside": beside, "quant": bool(more), "load_s": round(time.time() - t, 2)}; st = c.images_status(); x["settles"] = lp.read_text(errors = "replace").count("R31X settle")
            x["status"] = {k: st.get(k) for k in ("engine", "offload_policy", "transformer_quant", "speed_mode")}
            if i in (2, 8): t = time.time(); c.images_generate("a red fox in the snow", width = 512, height = 512, seed = 1); x["picture_s"] = round(time.time() - t, 2)
            c.images_unload(); time.sleep(3); r["runs"].append(x); print(json.dumps(x), flush = True); save()
    finally:
        stop(srv); stop(q); L = [l for l in lp.read_text(errors = "replace").splitlines() if pw not in l and "assword" not in l]; r["settles"] = [l[:200] for l in L if "R31X settle" in l]; out.with_name(f"server_{a.state}.log").write_text("\n".join(l[:900] for l in L if "progress" not in l))
except Exception: r["error"] = traceback.format_exc()[-1800:]; print(r["error"], flush = True)
r["min"] = round((time.time() - T0) / 60, 1); save(); print(*r.get("settles", []), sep = "\n", flush = True)
