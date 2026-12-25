"""Cancel real exports of a small model mid save in this checkout and report what is left on disk."""
import argparse, json, os, shutil, subprocess, sys, tempfile
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--state", required = True)
ap.add_argument("--checkout", required = True, type = Path)
ap.add_argument("--out", required = True, type = Path)
a = ap.parse_args()
home = Path(tempfile.mkdtemp(prefix = f"exp_{a.state}_", dir = os.environ.get("RUNNER_TEMP")))
(home / "tmp").mkdir()
env = dict(os.environ, ARM_BACKEND = str(a.checkout.resolve() / "studio" / "backend"), UNSLOTH_STUDIO_HOME = str(home / "studio"),
           TMPDIR = str(home / "tmp"), TEMP = str(home / "tmp"), TMP = str(home / "tmp"), PYTHONUTF8 = "1")
r = subprocess.run([sys.executable, "-u", str(Path(__file__).with_name("export_e2e.py")), "--side", a.state, str(home)],
                   env = env, stdout = subprocess.PIPE, stderr = subprocess.STDOUT, text = True, encoding = "utf-8", errors = "replace", timeout = 2400)
print(r.stdout[-30000:], flush = True)
f = home / "out.json"
obs = json.loads(f.read_text(encoding = "utf-8")) if f.exists() else {}
obs.update(state = a.state, rc = r.returncode, tail = r.stdout[-3000:])
a.out.write_text(json.dumps(obs, indent = 1), encoding = "utf-8")
shutil.rmtree(home, ignore_errors = True)
