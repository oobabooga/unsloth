#!/usr/bin/env python3
"""Probe: Studio's own time, token counts and prompt cache use per step of a scripted tool run. Old main, new main and THIS checkout take turns; the base state only reports."""
import argparse, json, os, shutil, subprocess, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser(); ap.add_argument("--state", required=True); ap.add_argument("--checkout", required=True, type=Path); ap.add_argument("--out", required=True, type=Path)
ap.add_argument("--what", default="cpu"); ap.add_argument("--models", default=""); ap.add_argument("--reps", type=int, default=3); ap.add_argument("--cases", default=""); ap.add_argument("--budget-min", type=float, default=100); ap.add_argument("--arms", default="before,now,after,now2"); ap.add_argument("--micro", default="1"); ap.add_argument("--undo2", default=""); ap.add_argument("--undo", default="", help="patch file next to this one: arm slim is this checkout without it")
a = ap.parse_args(); T0 = time.time()
# "ctx=8192,calls=10;..." instead of flags: the checker of the workflow reads flags as ours.
given = [" ".join("--" + x.replace("=", " ") for x in c.split(",")) for c in a.cases.replace("+", ";").split(";") if c]
if a.state == "base":
    a.out.write_text(json.dumps({"state": a.state, "rc": 0, "rows": [], "setup": ["skipped: every arm runs in the head state"]})); sys.exit(0)
root = a.checkout.resolve(); work = a.out.resolve().parent / "arms"; work.mkdir(parents=True, exist_ok=True)
sh = lambda *c, **k: subprocess.run(c, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, **k)
TREES = {"after": root}
for name, sha in (("before", "a67694827683a89dc8d072b81a6bac64d8bbfb92"), ("now", "4e2334a0c309d226d89a068998643c323afc4d52")):
    d = work / name; sh("git", "init", "-q", str(d)); p = sh("git", "-C", str(d), "fetch", "-q", "--depth", "1", "https://github.com/unslothai/unsloth", sha); print(p.stdout[-500:])
    p = sh("git", "-C", str(d), "-c", "advice.detachedHead=false", "checkout", "-q", "FETCH_HEAD"); print(p.stdout[-500:]); TREES[name] = d
    assert (d / "studio/backend/core/inference/llama_cpp.py").exists(), name
TREES["now2"] = TREES["now"]
def without(name, patches):
    TREES[name] = work / name; shutil.copytree(root / "studio/backend", work / name / "studio/backend", ignore=shutil.ignore_patterns("node_modules", "__pycache__"))
    for q in patches:
        p = sh("patch", "-R", "-p1", "-i", str(HERE / q), cwd=work / name) if shutil.which("patch") else sh("git", "apply", "-R", "--whitespace=nowarn", "--unsafe-paths", "--directory", str(work / name), str(HERE / q), cwd="/"); print("UNDO", name, p.stdout, flush=True); assert p.returncode == 0
if a.undo: without("slim", [x for x in (a.undo2, a.undo) if x])
if a.undo2: without("counts", [a.undo2])
from huggingface_hub import hf_hub_download
env = dict(os.environ, RAG_EMBED_DEVICE="cpu", TOKENIZERS_PARALLELISM="false", PYTHONUNBUFFERED="1", PYTHONHASHSEED="0", OMP_NUM_THREADS="2", P0_TMP=str(work), OWN_TPL="1")
env.setdefault("HF_HOME", str(Path(os.environ.get("AMD_CI_WORK", str(work))) / "hf"))
tok = work / "tok"; tok.mkdir(exist_ok=True)
for f in ("tokenizer.json", "chat_template.jinja"): shutil.copy(hf_hub_download("unsloth/Qwen3.5-4B", f, cache_dir=env["HF_HOME"]), tok / f)
rows, log = [], []
def save(): a.out.write_text(json.dumps({"state": a.state, "rc": 0, "rows": rows, "setup": log}))
def run(arm, args, rep, case):
    if time.time() - T0 > a.budget_min * 60:
        if "BUDGET" not in log: log.append("BUDGET")
        return
    try: p = sh(sys.executable, str(HERE / "loop.py"), "--backend", str(TREES[arm] / "studio/backend"), "--label", arm, *args, env=env, timeout=2700); text = p.stdout
    except subprocess.TimeoutExpired as e: text = "TIMEOUT " + str(e.stdout)[-800:]
    got = [json.loads(x) for x in text.splitlines() if x.startswith('{"label"')]
    if not got: log.append(f"FAILED {arm} {case}: {text[-1500:]}"); print("FAILED", arm, case, text[-3000:], flush=True)
    for r in got: r["case"], r["round"] = case, rep; rows.append(r); print("ROW", json.dumps({k: v for k, v in r.items() if k != "per"})[:1500], flush=True)
    save()
arms = a.arms.split(",")
if a.what == "mem":
    for arm in ("slim", "after", "slim", "after"):
        p = sh(sys.executable, str(HERE / "quick.py"), str(TREES[arm]), "x", env=env, timeout=3000); log.append(f"QUICK {arm}\n{p.stdout[-3000:]}"); print(log[-1], flush=True)
    for arm in ("slim", "after"):
        p = sh(sys.executable, str(HERE / "mem2.py"), str(TREES[arm]), "x", env={**env, "LIM": "1024,2048,4096,8192,16384,32768"}, timeout=6000); log.append(f"MEM {arm}\n{p.stdout[-6000:]}"); print(log[-1], flush=True)
    save(); sys.exit()
if a.what == "cpu":
    CASES = given or ["--ctx 4096 --calls 20 --page 5000", "--ctx 8192 --calls 5 --page 20000", "--ctx 8192 --calls 50 --page 20000", "--ctx 32768 --calls 50 --page 60000",
        "--ctx 131072 --calls 60 --page 100000", "--ctx 262144 --calls 60 --page 100000", "--ctx 8192 --calls 20 --page 2000000", "--ctx 8192 --calls 30 --kind read_on --page 200000",
        "--ctx 262144 --calls 20 --page 20000 --turns 3", "--ctx 131072 --calls 0 --no-tools --hist 60 --turns 3", "--ctx 8192 --calls 0 --no-tools --hist 60 --turns 3", "--ctx 8192 --calls 0 --no-tools --hist 4 --turns 3", "--ctx 131072 --calls 500 --kind small --page 700", "--ctx 8192 --calls 50 --page 20000 --temporary", "--ctx 32768 --calls 200 --kind small --page 700 --temporary", "--ctx 8192 --calls 200 --page 8000", "--ctx 8192 --calls 500 --page 8000"]
    if a.micro == "1":
        for rep in range(a.reps):
            for arm in [x for x in arms if x != "before"]:
                p = sh(sys.executable, str(HERE / "micro.py"), str(TREES[arm]), str(work / f"micro_{arm}.jsonl"), env={**env, "REPS": "1"}, timeout=3000); print(arm, p.stdout[-4000:], flush=True)
        for arm in [x for x in arms if x != "before"]:
            for x in (work / f"micro_{arm}.jsonl").read_text().splitlines(): rows.append({**json.loads(x), "label": arm, "micro": True})
        for arm in [x for x in ("now", "after") if x in arms]:
            p = sh(sys.executable, str(HERE / "rx.py"), str(TREES[arm]), env=env, timeout=2700); log.append(f"RX {arm}: {p.stdout[-4000:]}"); print(log[-1], flush=True)
        save()
    for rep in range(a.reps):
        for case in CASES:
            for arm in (arms if rep % 2 == 0 else arms[::-1]): run(arm, [*case.split(), "--tok", str(tok)], rep, case)
else:
    sys.path.insert(0, str(HERE)); from pin import pin_llama_cpp
    env["UNSLOTH_LLAMA_CPP_PATH"] = pin_llama_cpp(); log.append("LLAMA_CPP " + env["UNSLOTH_LLAMA_CPP_PATH"])
    CASES = given or ["--ctx 4096 --calls 24 --page 5000", "--ctx 8192 --calls 30 --page 20000", "--ctx 32768 --calls 30 --page 60000", "--ctx 32768 --calls 6 --page 6000 --turns 3", "--ctx 32768 --calls 0 --no-tools --hist 6 --turns 3 --gen 64"]
    for m in a.models.split(","):
        repo, f = m.rsplit(":", 1); path = hf_hub_download(repo, f, cache_dir=env["HF_HOME"])
        for rep in range(a.reps):
            for case in CASES:
                for arm in (arms if rep % 2 == 0 else arms[::-1]): run(arm, [*case.split(), "--gguf", path], rep, case)
save(); print("END", len(rows), round(time.time() - T0), "s", flush=True)
