#!/usr/bin/env python3
"""Probe: the always-on agent with a real model in a small window, on THIS checkout with a real GGUF. Observes only."""
import argparse, json, os, subprocess, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
PYSPY = str(HERE / "pyspy" / "bin" / "py-spy")
def get_pyspy():
    if not os.path.exists(PYSPY):
        for cmd in ([sys.executable, "-m", "pip", "install", "-q", "--target", str(HERE / "pyspy"), "py-spy"], ["uv", "pip", "install", "-q", "--target", str(HERE / "pyspy"), "py-spy"]):
            try:
                if subprocess.run(cmd, timeout=180).returncode == 0: break
            except Exception as e: print("py-spy", repr(e), flush=True)
    print("PYSPY", os.path.exists(PYSPY), flush=True)
def native_stacks(pid, path):
    """Every thread of a stuck process, native frames included; twice, so a slow one can be told from a stuck one."""
    import time
    for k in range(2):
        with open(path, "a") as out: out.write(f"##### dump {k + 1} of pid {pid}\n"); out.flush(); subprocess.run([PYSPY, "dump", "--native", "--pid", str(pid)], stdout=out, stderr=subprocess.STDOUT, timeout=120)
        time.sleep(5)
def guarded(cmd, env, stdout, stderr, timeout, quiet=300):
    """Ends a process that writes nothing for `quiet` seconds or left a stack dump, after taking its native stacks."""
    import time
    log = Path(stdout.name); own = Path(str(log)[:-4] + ".stacks.log"); t0 = last = time.time(); size = -1; dumped = False
    p = subprocess.Popen(cmd, env=env, stdout=stdout, stderr=stderr)
    while p.poll() is None:
        time.sleep(2); now = log.stat().st_size
        if now != size: size, last = now, time.time()
        frozen = time.time() - last > quiet or time.time() - t0 > timeout; asked = own.exists() and own.stat().st_size > 0
        if (frozen or asked) and not dumped:
            dumped = True; print("SILENT" if frozen else "SLOW TURN", log.name, f"{time.time() - t0:.0f}s", flush=True)
            try: native_stacks(p.pid, str(log)[:-4] + ".native.log")
            except Exception as e: print("no native stacks", repr(e), flush=True)
            print(Path(str(log)[:-4] + ".native.log").read_text(errors="replace")[:9000], flush=True)
        if frozen: p.kill(); p.wait(); return 124
    return p.returncode
def both_arms(checkout, state):
    """Both arms get the merged branch (pr.diff); head also gets the new commits (head.diff)."""
    for name in ["pr.diff"] + (["head.diff"] if state == "head" else []):
        r = subprocess.run(["git", "apply", "--whitespace=nowarn", str(HERE / name)], cwd=checkout, capture_output=True, text=True)
        print("APPLIED", name, r.returncode, r.stderr[:400], flush=True)
        if r.returncode: raise SystemExit(name + " did not apply")
    has = (checkout / "studio/backend/core/claw/memory_view.py").exists()
    new = "b/studio/backend/core/claw/memory_view.py\nnew file" in (HERE / "head.diff").read_text(errors="replace")
    if has != (state == "head" or not new): raise SystemExit("wrong code in this arm")
    return f"{state}: new commits there {has}"
def main():
    get_pyspy(); ap = argparse.ArgumentParser()
    ap.add_argument("--state", required=True); ap.add_argument("--checkout", required=True, type=Path); ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--repo", required=True); ap.add_argument("--file", required=True); ap.add_argument("--ctx", default="4096"); ap.add_argument("--limit", default="300"); ap.add_argument("--seeds", default="1"); ap.add_argument("--part", required=True); ap.add_argument("--budget", default="4200")
    a = ap.parse_args(); backend = a.checkout.resolve() / "studio" / "backend"; runs, setup, rcs = [], [], []; setup.append('BOTH ' + both_arms(a.checkout.resolve(), a.state))
    models = list(zip(a.repo.split("+"), a.file.split("+")))   # several models: the seeds of the second one start with 2, ...
    jobs = [(x.split(":")[0], (x.split(":") + [a.ctx])[1], f"{m + 1}{seed}" if len(models) > 1 else seed, m) for seed in a.seeds.split(",") for m in range(len(models)) for x in a.part.split(",")]
    env0 = dict(os.environ); env0.setdefault("HF_HOME", str(Path(os.environ.get("AMD_CI_WORK", str(a.out.resolve().parent))) / "hf"))
    if "AMD_CI_WORK" in os.environ or "HF_HOME" in os.environ:   # a large file takes longer than a silent run may
        for repo, file in models: print("FETCH", file, subprocess.run([sys.executable, "-c", "import sys; from huggingface_hub import hf_hub_download as d; d(*sys.argv[1:])", repo, file], env=env0, timeout=3600).returncode, flush=True)
    for part, ctx, seed, m in jobs:
        a.repo, a.file = models[m]
        res = a.out.resolve().with_suffix(f".mem_{part}_{ctx}_{seed}.json"); home = a.out.resolve().parent / f"realhome_{a.state}_{part}_{ctx}_{seed}"; home.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ, STUDIO_BACKEND=str(backend), EVAL_STUDIO_HOME=str(home), INSTALL_STUDIO_HOME=os.environ.get("UNSLOTH_STUDIO_HOME", ""), RAG_EMBED_DEVICE="cpu", RAG_EMBED_BACKEND="sentence-transformers", PYTHONUNBUFFERED="1")
        env.setdefault("HF_HOME", str(Path(os.environ.get("AMD_CI_WORK", str(home))) / "hf"))
        with open(str(res) + ".log", "w") as log: rcs.append(guarded([sys.executable, str(HERE / "agent_mem.py"), "--arm", a.state, "--repo", a.repo, "--file", a.file, "--ctx", ctx, "--limit", a.limit, "--part", part, "--budget", a.budget, "--seed", seed, "--out", str(res)], env=env, stdout=log, stderr=subprocess.STDOUT, timeout=float(a.budget) + 600))
        text = Path(str(res) + ".log").read_text(errors="replace"); print("\n".join(x[:700] for x in text.splitlines() if x.startswith(("TURN","SUMMARY","RES","Traceback","FINISHED","NOTICE")))[-14000:]); setup += [x[:400] for x in text.splitlines() if x.startswith(("LLAMA_CPP", "TREE", "LOADED", "SUMMARY", "FINISHED"))]
        if res.exists(): runs += [dict(r, seed=seed, when=f"{part} {ctx}: {r['when']}") for r in json.loads(res.read_text())["results"]]
        import shutil; shutil.rmtree(home, ignore_errors=True)
    a.out.write_text(json.dumps({"state": a.state, "rc": max(rcs), "setup": setup, "runs": runs}, indent=1, ensure_ascii=False), encoding="utf-8")
    return 0
if __name__ == "__main__": sys.exit(main())
