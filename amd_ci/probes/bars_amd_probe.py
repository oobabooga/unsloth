#!/usr/bin/env python3
"""Probe: Studio chats whose commands write long output, on main or a first change (base) and with the change (head); both versions run in the head state, the models of a plan side by side."""
import argparse, json, os, subprocess, sys, threading, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser(); ap.add_argument("--state", required=True); ap.add_argument("--checkout", required=True); ap.add_argument("--out", required=True); ap.add_argument("--plan", required=True); ap.add_argument("--kit", required=True); ap.add_argument("--arms", default="base+head"); ap.add_argument("--ctx", default="8192"); ap.add_argument("--think", default="0"); ap.add_argument("--seeds", default="5"); ap.add_argument("--limit-min", default="90"); a = ap.parse_args()
out = Path(a.out).resolve(); rows, setup = [], []
def sh(*c): p = subprocess.run(c, capture_output=True, text=True); print(c[-2:], p.returncode, p.stderr[-300:] if p.returncode else "", flush=True); assert not p.returncode
if a.state == "head":
    w = out.parent / "bw"; w.mkdir(parents=True, exist_ok=True); sha = (HERE / f"{a.kit}_sha").read_text().strip()
    for arm in a.arms.split("+"):
        d = str(w / arm); sh("git", "init", "-q", d); sh("git", "-C", d, "fetch", "-q", "--depth", "1", "https://github.com/unslothai/unsloth", sha); sh("git", "-C", d, "checkout", "-q", "FETCH_HEAD"); p = HERE / f"{a.kit}_{arm}.patch"
        if p.exists(): sh("git", "-C", d, "apply", str(p))
    def run(m):
        n = m.split("/")[-1].split(":")[0]; f = out.with_suffix(f".{n}.rows.jsonl")
        for arm in a.arms.split("+"):
            env = dict(os.environ, STUDIO_BACKEND=str(w / arm / "studio" / "backend"), INSTALL_STUDIO_HOME=os.environ.get("UNSLOTH_STUDIO_HOME", ""), RAG_EMBED_DEVICE="cpu", PYTHONUNBUFFERED="1", TOKENIZERS_PARALLELISM="false"); env.setdefault("HF_HOME", str(Path(os.environ.get("AMD_CI_WORK", str(w))) / "hf")); L = out.with_suffix(f".{n}.{arm}.log")
            with open(L, "w") as l: rc = subprocess.run([sys.executable, str(HERE / f"{a.kit}_chat.py"), "--model", m, "--arm", arm, "--out", str(f), "--limit-min", a.limit_min, "--seeds", a.seeds, "--ctx", a.ctx, "--think", a.think], env=env, stdout=l, stderr=subprocess.STDOUT).returncode
            t = L.read_text(errors="replace"); setup.extend([f"{n} {arm}: " + x[:300] for x in t.splitlines() if x.startswith(("LOADED", "BUDGET", "ERR", "TREE"))][:12] + ([f"{n} {arm} failed: " + t[-1800:]] if rc else [])); print(n, arm, rc, t[-3000:], flush=True)
        if f.exists(): rows.extend(json.loads(x) for x in f.read_text().splitlines())
    ts = [threading.Thread(target=run, args=(m,)) for m in a.plan.split("+")]; [t.start() for t in ts]; [t.join() for t in ts]
out.write_text(json.dumps(dict(state=a.state, setup=setup, rows=rows), indent=1, ensure_ascii=False), encoding="utf-8")
