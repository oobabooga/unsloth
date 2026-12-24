#!/usr/bin/env python3
"""Runs the PowerShell blocks of the command file as they are, in a folder of its own, with a wheel built from the head state."""
import argparse, json, os, re, shutil, subprocess, sys, tempfile, time
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument("--state", required = True); ap.add_argument("--checkout", required = True); ap.add_argument("--out", required = True, type = Path); ap.add_argument("--python", default = sys.executable); ap.add_argument("--timeout", type = int, default = 6000)
a = ap.parse_args(); obs = {"state": a.state, "runs": {}}; save = lambda: a.out.write_text(json.dumps(obs, indent = 1, default = str), encoding = "utf-8"); save()
if a.state != "head": sys.exit(0)
HERE = Path(__file__).resolve().parent; work = Path(tempfile.mkdtemp(prefix = "wbnc_"))
p = subprocess.run(["uv", "build", "--wheel", "-o", str(work), str(Path(a.checkout).resolve())], capture_output = True, text = True, encoding = "utf-8", errors = "replace")
obs["wheel"] = [p.returncode, p.stderr[-600:], [f.name for f in work.glob("*.whl")]]; save()
shutil.copy(HERE / "strix_test.py", work)
text = (HERE / "wbn_cmds.txt").read_text(encoding = "utf-8"); blocks = re.findall(r"## (\d)\.[^\n]*\n(?:(?!##|```)[^\n]*\n)*```powershell\n(.*?)```", text, re.S)
script = "\n".join(f'Write-Output "@@ {n} $((Get-Date).ToString("HH:mm:ss"))"\n{b}' for n, b in blocks).replace('$W = "C:\\wbn"', f'$W = "{work}"') + '\nWrite-Output "@@ 9 $((Get-Date).ToString("HH:mm:ss"))"\nGet-ChildItem "$W\\venv" -Recurse -File | Measure-Object Length -Sum | ForEach-Object { "venv GB " + [math]::Round($_.Sum/1GB,2) }\n'
(work / "all.ps1").write_text(script, encoding = "utf-8-sig")
env = {k: v for k, v in os.environ.items() if k not in ("PIP_CONSTRAINT", "UV_CONSTRAINT", "PYTHONPATH", "VIRTUAL_ENV") and not k.startswith("UNSLOTH_BNB")}
t = time.time(); p = subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(work / "all.ps1")], capture_output = True, text = True, encoding = "utf-8", errors = "replace", env = env, cwd = str(work), timeout = a.timeout)
obs["sec"] = round(time.time() - t); obs["printed"] = p.stdout[-6000:]; obs["err"] = p.stderr[-3000:]
for m in ("4bit", "8bit", "adamw_8bit", "gguf"):
    f = work / f"{m}.log"; raw = f.read_bytes() if f.exists() else b""; s = raw.decode("utf-16" if raw[:2] == b"\xff\xfe" else "utf-8", "replace")
    line = [l for l in s.splitlines() if l.startswith(("PASS", "FAIL"))]; obs["runs"][m] = {"line": line[-1] if line else None}
    if not line or line[-1].startswith("FAIL"): obs["runs"][m]["tail"] = s[-2500:]
obs["bnb_absent"] = "bitsandbytes installed: False" in p.stdout; save(); shutil.rmtree(work, ignore_errors = True)
