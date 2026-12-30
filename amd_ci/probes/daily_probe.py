#!/usr/bin/env python3
"""Probe: everyday jobs through a command line agent on Windows, today's and the repaired program; all in the head state."""
import argparse, glob, gzip, hashlib, json, os, subprocess, sys, urllib.request
from pathlib import Path
HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser(); ap.add_argument("--state", required=True); ap.add_argument("--checkout", required=True); ap.add_argument("--out", required=True); ap.add_argument("--plan", required=True); ap.add_argument("--arms", default="now,fixed,bash"); ap.add_argument("--seeds", default="2"); ap.add_argument("--seed0", default="0"); ap.add_argument("--side", type=int, default=2); ap.add_argument("--limit-min", default="100"); a = ap.parse_args()
out = Path(a.out).resolve(); rows, setup = [], []
def get(url, want=None):
    z = urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "test"}), timeout=600).read()
    if want: assert hashlib.sha256(z).hexdigest() == want, "wrong file"
    return z
if a.state == "head":
    w = out.parent / "daily"; w.mkdir(parents=True, exist_ok=True); exes = {"now": w / "now" / "mimir.exe", "fixed": w / "fixed" / "mimir.exe"}
    for k, want in (("now", "ee1e72f76aeae60a15e93cf381d9ecd7687290c6860c09358076722b6035b2da"), ("fixed", "50928d142527d5cefa889b4e6d952ea0cc255033476fd8ca54bb98c90d799cee")): exes[k].parent.mkdir(exist_ok=True); exes[k].write_bytes(gzip.decompress(get("https://raw.githubusercontent.com/danielhanchen/unsloth-staging-2/" + dict(now="5d15f670a64aaf8564995ba1d88ef3be5b3a3582", fixed="35aa1cf81561679e377a53d239373760307fdf90")[k] + f"/{k}.gz", want)))
    exe = exes["fixed"]; bins = f"now={exes['now']};fixed={exe};bash={exe}"
    setup.append(subprocess.run([str(exe), "--version"], capture_output=True, text=True).stdout.strip())
    env = dict(os.environ, STUDIO_BACKEND=str(Path(a.checkout).resolve() / "studio" / "backend"), INSTALL_STUDIO_HOME=os.environ.get("UNSLOTH_STUDIO_HOME", ""), PYTHONUNBUFFERED="1", PYTHONUTF8="1", TOKENIZERS_PARALLELISM="false"); env.setdefault("HF_HOME", str(Path(os.environ.get("AMD_CI_WORK", str(w))) / "hf"))
    if "bash" in a.arms and not os.path.exists(r"C:\Program Files\Git\bin\bash.exe"):
        rel = json.loads(get("https://api.github.com/repos/git-for-windows/git/releases/latest")); asset = next(x for x in rel["assets"] if x["name"].startswith("PortableGit") and x["name"].endswith("64-bit.7z.exe") and "arm64" not in x["name"])
        sfx = w / "git.7z.exe"; sfx.write_bytes(get(asset["browser_download_url"], (asset.get("digest") or "").removeprefix("sha256:") or None)); subprocess.run([str(sfx), "-y", "-o" + str(w / "Git")], check=True, capture_output=True); env["TRIAL_BASH"] = str(w / "Git" / "bin" / "bash.exe"); setup.append("bash " + env["TRIAL_BASH"] + " " + str(os.path.exists(env["TRIAL_BASH"])))
    plan = a.plan.split("+")
    for i in range(0, len(plan), a.side):
        run = []
        for m in plan[i:i + a.side]:
            f = out.with_suffix("." + m.split("/")[-1].split(":")[0] + ".rows.jsonl"); log = open(f.with_suffix(".log"), "w", encoding="utf-8")
            run.append((m, f, subprocess.Popen([sys.executable, str(HERE / "daily_run.py"), "--model", m, "--out", str(f), "--bin", bins, "--arms", a.arms, "--seeds", a.seeds, "--seed0", a.seed0, "--limit-min", a.limit_min], env=env, stdout=log, stderr=subprocess.STDOUT)))
        for m, f, p in run:
            p.wait(); t = f.with_suffix(".log").read_text(encoding="utf-8", errors="replace"); setup += [m + ": " + x[:300] for x in t.splitlines() if x.startswith(("LOADED", "BUDGET", "FATAL", "ERR"))] + ([m + " failed: " + t[-1500:]] if p.returncode else []); print(m, p.returncode, t[-7000:], flush=True)
            if f.exists(): rows += [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines()]
out.write_text(json.dumps(dict(state=a.state, setup=setup, rows=rows), indent=1, ensure_ascii=False), encoding="utf-8")
