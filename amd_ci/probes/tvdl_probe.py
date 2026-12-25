#!/usr/bin/env python3
"""New processes: do the Radeon build threads and the load of a library with HIP kernels wait for each other? Plan: MODE-DELAYMS-N,..."""
import argparse, json, mmap, os, shutil, signal, site, subprocess, sys, time
from pathlib import Path
p = argparse.ArgumentParser(); p.add_argument("--state", required = True); p.add_argument("--checkout", required = True); p.add_argument("--out", required = True); p.add_argument("--plan", default = ""); p.add_argument("--limit-min", type = float, default = 40)
a, _ = p.parse_known_args(); out = Path(a.out).resolve(); out.parent.mkdir(parents = True, exist_ok = True); T0 = time.time(); r = {"state": a.state, "runs": []}; WIN = os.name == "nt"
save = lambda: out.write_text(json.dumps(r, indent = 1), encoding = "utf-8")
tmp = Path(os.environ.get("RUNNER_TEMP") or "/tmp") / "tvdl"; tmp.mkdir(parents = True, exist_ok = True)
if a.state == "head":
    hits = []
    for d in {Path(x) for x in site.getsitepackages() + sys.path if "site-packages" in str(x)}:
        for f in [*d.rglob("*.so*"), *d.rglob("*.pyd"), *d.rglob("*.dll")]:
            if not f.is_file() or f.stat().st_size < 100: continue
            with open(f, "rb") as h, mmap.mmap(h.fileno(), 0, access = mmap.ACCESS_READ) as m:
                if m.find(b"hip_fat") >= 0 or m.find(b"__hipRegisterFatBinary") >= 0: hits.append(str(f.relative_to(d)))
    r["hip_libs"] = sorted(set(hits)); print("HIP LIBS", r["hip_libs"], flush = True)
    import importlib.metadata as md
    r["versions"] = {k: next((md.version(k) for _ in [0] if any(True for _ in md.distributions(name = k))), None) for k in ("torch", "torchvision", "bitsandbytes", "diffusers", "transformers", "triton", "torchao")}; print(r["versions"], flush = True); save()
    words = [w.split("-") for w in a.plan.split(",")]
    for i in range(max(int(n) for *_, n in words)):
        for word, d, n in words:
            mode = word.removesuffix("D")
            if i >= int(n) or time.time() - T0 > 60 * a.limit_min: continue
            tag = f"{word}_{d}_{i:02d}"; f = out.parent / f"child_{tag}.json"; home = tmp / tag; shutil.rmtree(home, ignore_errors = True); home.mkdir(parents = True)
            env = {k: v for k, v in os.environ.items() if "TOKEN" not in k}; env.update(AMD_COMGR_CACHE_DIR = str(home / "comgr"), TRITON_CACHE_DIR = str(home / "triton"), UNSLOTH_STUDIO_HOME = str(home), PYTHONUNBUFFERED = "1", TVDL_DRAIN = str(int(word.endswith("D"))))
            t = time.time(); q = subprocess.Popen([sys.executable, str(Path(__file__).resolve().parent / "tvdl/child.py"), str(Path(a.checkout).resolve() / "studio/backend"), mode, d, str(f)], env = env, stdout = subprocess.PIPE, stderr = subprocess.STDOUT, text = True, start_new_session = not WIN)
            try: log, _ = q.communicate(timeout = 45)
            except subprocess.TimeoutExpired:
                q.kill() if WIN else os.killpg(q.pid, signal.SIGKILL); log, _ = q.communicate(); log = "KILLED " + log
            x = json.loads(f.read_text()) if f.exists() else {"mode": mode}; x.update(tag = tag, rc = q.returncode, wall = round(time.time() - t, 1)); st = Path(str(f) + ".stacks"); s = st.read_text(errors = "replace") if st.exists() else ""
            x["hung"] = "Timeout" in s or log.startswith("KILLED"); x["log"] = "" if x.get("ok") else log[-600:]
            if not x["hung"]: st.unlink(missing_ok = True)
            r["runs"].append(x); save(); print("RUN", json.dumps(x)[:900], flush = True); shutil.rmtree(home, ignore_errors = True)
save(); print("done", flush = True)
