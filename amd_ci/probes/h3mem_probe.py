#!/usr/bin/env python3
"""MiniMax-H3 video memory guards on gfx1151: one fresh process per arm on this state's tree. Observes only.
arms: plain; ballast16 (another process holds 16 GB of RAM); cap31 (MemoryMax=31G); pool64 (another process holds GPU memory so that
64 GB stay free, as on a 64 GB machine)."""
import argparse, json, os, shutil, subprocess, sys, time
from pathlib import Path

ap = argparse.ArgumentParser()
for n in ("state", "checkout", "out"):
    ap.add_argument("--" + n, required=True)
ap.add_argument("--arms", default="plain")
a, _ = ap.parse_known_args()
HERE = Path(__file__).resolve().parent
out = Path(a.out).resolve()
work = out.parent / f"arms_{a.state}"
work.mkdir(parents=True, exist_ok=True)
rt = Path(os.environ.get("RUNNER_TEMP") or out.parents[1])
env = {k: v for k, v in os.environ.items() if k not in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "GH_TOKEN", "GITHUB_TOKEN")}
env.update(HF_HOME=str(rt / "h3u_hf"), HF_HUB_DISABLE_IMPLICIT_TOKEN="1", PYTHONUNBUFFERED="1", PYTHONUTF8="1", HF_HUB_DISABLE_PROGRESS_BARS="1",
           UNSLOTH_DISABLE_AUTO_UPDATES="1", UNSLOTH_STUDIO_HOME=str(rt / f"h3u_home_{a.state}"))
root = str(Path(a.checkout).resolve() / "studio" / "backend")
obs = {"state": a.state, "arms": {}}
HOST = "import sys;x=bytearray(16*10**9);m=memoryview(x)\nfor i in range(0,len(x),4096): m[i]=1\nprint('HELD',flush=True);sys.stdin.read()"
HOST47 = HOST.replace("16*10**9", "47*10**9")
GPU = ("import sys,torch\nf,t=torch.cuda.mem_get_info();h=max(0,f-64*2**30);x=[torch.ones(min(2**30,h-i),dtype=torch.uint8,device='cuda') for i in range(0,h,2**30)]\n"
       "torch.cuda.synchronize();print('HELD',h,torch.cuda.mem_get_info(),flush=True);sys.stdin.read()")
for arm in a.arms.split(","):
    res = work / f"{arm}.json"
    clips = "2" if arm == "ballast16" else "1"
    cmd = [sys.executable, "-u", str(HERE / "h3mem_arm.py"), "--root", root, "--out", str(res), "--clips", clips]
    arm_env = dict(env, UNSLOTH_DIFFUSION_ALLOW_OVERSIZED_LOAD="1") if arm == "cap31pool" else env
    if arm in ("cap31", "cap31pool"):
        pre = ["systemd-run", "--user", "--scope", "--quiet", "-p", "MemoryMax=31G", "-p", "MemorySwapMax=0"]
        try:
            ok = subprocess.run([*pre, "true"], capture_output=True, text=True, timeout=30)
            why = "" if ok.returncode == 0 else ok.stderr[-300:]
        except Exception as e:  # noqa: BLE001
            why = repr(e)
        if why:
            obs["arms"][arm] = {"verdict": "void", "why": "no MemoryMax scope on this runner: " + why}
            continue
        cmd = pre + cmd
    hold = None
    line = ""
    if arm in ("ballast16", "pool64", "bal47", "cap31pool"):
        hold = subprocess.Popen([sys.executable, "-c", {"ballast16": HOST, "bal47": HOST47, "cap31pool": GPU.replace("64*2**30", "56*2**30")}.get(arm, GPU)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
        while "HELD" not in line:
            line = hold.stdout.readline()
            if not line:
                break
    t = time.time()
    log = work / f"{arm}.log"
    with open(log, "wb") as fh:
        try:
            rc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, env=arm_env, cwd=root, timeout=5400).returncode
        except subprocess.TimeoutExpired:
            rc = "timeout"
    if hold is not None:
        hold.stdin.close()
        hold.wait(timeout=120)
    r = json.loads(res.read_text(encoding="utf-8")) if res.exists() else {"verdict": "missing"}
    text = log.read_text(encoding="utf-8", errors="replace")
    r.update(rc=rc, wall_s=round(time.time() - t, 1), held=line.strip(), keylines=[x[-500:] for x in text.splitlines() if any(k in x for k in ("h3_placement", "h3_te_file", "refusing", "h3_vae_trim", "uploaded one module", "read through a shared"))][:20])
    if r["verdict"] != "ok":
        r["tail"] = text[-2500:]
    obs["arms"][arm] = r
    out.write_text(json.dumps(obs, indent=1, default=str), encoding="utf-8")
    time.sleep(8)
out.write_text(json.dumps(obs, indent=1, default=str), encoding="utf-8")
shutil.rmtree(rt / f"h3u_home_{a.state}", ignore_errors=True)
