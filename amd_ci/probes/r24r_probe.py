#!/usr/bin/env python3
"""FLUX.2 klein 4B in INT8 on gfx1151, main (wo) against the change (on). Plan, words separated by commas:
pic:ARM:COUNT  one load, two warm pictures, COUNT pictures (ARM ref, wo, on; a digit at the end names a repeat)
first:ARM      new Studio home: load + 2 pictures in a new process, then the same again on the used home
lora:ARM       picture, with LoRA, without; then a load that names the LoRA
start:ARM:N    N times: new Studio home, load, end (ARM wa = main's code with UNSLOTH_NATIVE_INT8_ACT=1; wz, oz = Z-Image on main's code and on the change)
Every part has its own time limit; one that passes it leaves the stacks of all threads and is ended, the next part starts."""
import argparse, json, os, shutil, signal, subprocess, sys, threading, time
from pathlib import Path
p = argparse.ArgumentParser(); p.add_argument("--state", required = True); p.add_argument("--checkout", required = True); p.add_argument("--out", required = True); p.add_argument("--plan", default = ""); p.add_argument("--limit-min", type = float, default = 60)
a, _ = p.parse_known_args(); out = Path(a.out).resolve(); out.parent.mkdir(parents = True, exist_ok = True); T0 = time.time(); r = {"state": a.state, "runs": []}; H = Path(__file__).resolve().parent / "r24r"
tmp = Path(os.environ.get("RUNNER_TEMP") or "/tmp") / "r24r"; tmp.mkdir(parents = True, exist_ok = True); LIMIT = a.limit_min; WIN = os.name == "nt"
KEEP = ("SAMENOISE 0", "PIC", "STATUS", "LOAD ERROR", "Error", "diffusion.loaded", "RDNA Triton", "hosted", "LORA", "tile race")
save = lambda: out.write_text(json.dumps(r, indent = 1), encoding = "utf-8")


def tool(*names):
    for n in names:
        if shutil.which(n): return shutil.which(n)


def native_stacks(pid, f):
    """What the threads wait for, below Python (Linux)."""
    if WIN: return
    for t in sorted(Path(f"/proc/{pid}/task").glob("*")):
        try: f.write(f"{t.name} {(t / 'comm').read_text().strip()} {(t / 'stat').read_text().rsplit(')', 1)[1].split()[0]} wchan={(t / 'wchan').read_text()} syscall={(t / 'syscall').read_text().split()[:3]}\n")
        except Exception as e: f.write(f"{t.name} {type(e).__name__}\n")
    f.flush(); d = tmp / "pyspy"; uv = tool("uv")
    try:
        if not (d / "bin/py-spy").exists(): subprocess.run(([uv, "pip", "install", "--python", sys.executable] if uv else [sys.executable, "-m", "pip", "install"]) + ["--target", str(d), "py-spy"], stdout = f, stderr = f, timeout = 120)
        subprocess.run([str(d / "bin/py-spy"), "dump", "--native", "--pid", str(pid)], stdout = f, stderr = f, timeout = 120)
    except Exception as e: f.write(f"py-spy: {type(e).__name__}: {e}\n")


def run(cmd, env, cwd, log, limit):
    """Exit code of one part, or "limit": then its threads are in stacks_TAG.txt and it is ended with its children."""
    late = []
    with open(log, "w", encoding = "utf-8", buffering = 1) as f:
        q = subprocess.Popen(cmd, env = {**env, "R24R_STACKS_S": str(max(20, limit * 0.45))}, cwd = cwd, stdout = subprocess.PIPE, stderr = subprocess.STDOUT, text = True, encoding = "utf-8", errors = "replace", start_new_session = not WIN)
        def end():
            late.append(1); print(f"PART LIMIT {limit:.0f} s: {log.name}", flush = True)
            try:
                with open(log.with_name(log.name.replace("log_", "native_")), "w", encoding = "utf-8") as g: native_stacks(q.pid, g)
            finally:
                if WIN: subprocess.run(["taskkill", "/T", "/F", "/PID", str(q.pid)], capture_output = True)
                else: os.killpg(q.pid, signal.SIGKILL)
        w = threading.Timer(limit, end); w.daemon = True; w.start()
        for line in q.stdout:
            f.write(line)
            if any(k in line for k in KEEP): print(line.rstrip()[:300], flush = True)
        rc = q.wait(); w.cancel()
    return "limit" if late else rc


if a.state == "head":
    head = Path(os.path.abspath(a.checkout)) / "studio" / "backend"; diff = next(H.parent.parent.rglob("r24r_core.diff"), None) or next(Path.cwd().rglob("r24r_core.diff"))
    base = tmp / "base"; shutil.rmtree(base, ignore_errors = True); shutil.copytree(head, base / "studio" / "backend", ignore = shutil.ignore_patterns("__pycache__", "node_modules")); shutil.copytree(head.parents[1] / "unsloth", base / "unsloth", ignore = shutil.ignore_patterns("__pycache__"))
    fetched = set()
    text = diff.read_bytes().replace(b"\r\n", b"\n"); (tmp / "core.diff").write_bytes(text); crlf = b"\r\n" in (base / "studio/backend/core/inference/family_profile.py").read_bytes()
    if crlf:  # a Windows checkout may have CRLF: the copy goes back to LF
        for f in (base / "studio/backend/core/inference").glob("*.py"): f.write_bytes(f.read_bytes().replace(b"\r\n", b"\n"))
    q = subprocess.run(["git", "apply", "-R", "--verbose", str(tmp / "core.diff")], cwd = base, capture_output = True, text = True, env = {**os.environ, "GIT_CEILING_DIRECTORIES": str(tmp)}); r["reverse"] = (q.returncode, q.stderr[-600:]); print("reverse apply", r["reverse"], flush = True)
    trees = {"wo": base / "studio" / "backend", "on": head}; mark = lambda d: "rdna_explicit_w8a8_variants" in (d / "core/inference/family_profile.py").read_text(encoding = "utf-8")
    r["marks"] = {k: mark(d) for k, d in trees.items()}; assert r["marks"] == {"wo": False, "on": True}, r
    env = {k: v for k, v in os.environ.items() if "TOKEN" not in k and "API_KEY" not in k and k != "UNSLOTH_NATIVE_INT8_ACT"}; hf = os.environ.get("R24R_HF") or str(tmp / "hf")
    env.update(HF_HOME = hf, HF_HUB_CACHE = hf + "/hub", HF_ENDPOINT = "https://huggingface.co", HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", UNSLOTH_IS_PRESENT = "1", PYTHONUNBUFFERED = "1", PYTHONUTF8 = "1", SAME_NOISE_SEED = "42", R24R_END = str(T0 + 60 * LIMIT))
    for word in a.plan.split(","):
        kind, arm, *n = word.split(":"); tree = trees["on" if arm.startswith("o") else "wo"]; count = int((n or ["2"])[0]); steps = ("cold", "warm") if kind == "first" else [f"{i:02d}" for i in range(count)] if kind == "start" else ("",); part = {"pic": 600 + 20 * count, "first": 300, "lora": 600, "start": 90}[kind] * (1.5 if WIN else 1)
        home = tmp / ("home_" + word.replace(":", "_") if kind != "pic" else "home_pic_" + ("wo" if tree != head else "on")); kind != "pic" and shutil.rmtree(home, ignore_errors = True)
        for step in steps:
            if time.time() + 60 > T0 + 60 * LIMIT: r["runs"].append({"word": word, "step": step, "arm": arm, "cut": "no time left"}); save(); continue
            if kind == "start": shutil.rmtree(home, ignore_errors = True)
            tag = "_".join(x for x in (kind, arm, step) if x); jf = out.parent / f"{tag}.json"; lf = out.parent / f"log_{tag}.txt"; t = time.time()
            limit = part if (model := arm.endswith("z")) in fetched else max(part, 900); fetched.add(model)  # the first use of a model downloads it
            e = {**env, "UNSLOTH_STUDIO_HOME": str(home), "PYTHONPATH": os.pathsep.join([str(tree), *filter(None, [os.environ.get("R24R_PYDEPS"), os.environ.get("PYTHONPATH")])])}
            if kind == "pic": e.update(UNSLOTH_DIFFUSION_PREQUANT_CACHE = "0", UNSLOTH_DIFFUSION_NATIVE_CACHE_RESIDENT = "0")
            else: e.update(AMD_COMGR_CACHE_DIR = str(home / "comgr"))
            if arm.startswith("wa"): e.update(UNSLOTH_NATIVE_INT8_ACT = "1")
            rc = run([sys.executable, str(H / "arm.py"), kind, arm, str(out.parent), str(count), tag], e, tree, lf, min(limit, T0 + 60 * LIMIT - time.time()))
            x = json.loads(jf.read_text(encoding = "utf-8")) if jf.exists() else {"error": "no result: " + lf.read_text(encoding = "utf-8", errors = "replace")[-900:]}
            if rc == "limit": x["error"] = (f"HUNG: over {limit:.0f} s; " + str(x.get("error", "")))[:900]
            x.update(word = word, step = step, rc = rc, process_s = round(time.time() - t, 1), at_end_min = round((time.time() - T0) / 60, 1)); r["runs"].append(x); save()
r["min"] = round((time.time() - T0) / 60, 1); save(); print("done", r["min"], "min")
