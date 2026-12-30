"""One test of testq.py on one tree (base or head) of an AMD CI job. Observes only: exit code, minutes, last lines, and which GPU torch sees."""
import argparse, importlib.util, json, os, subprocess, sys, time

p = argparse.ArgumentParser()
for a in ("--state", "--checkout", "--out", "--test"):
    p.add_argument(a, required=True)
p.add_argument("--limit", type=float, required=True)
o = p.parse_args()
d = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "testq", o.test)
res = os.path.abspath(o.out) + "_files"
os.makedirs(res, exist_ok=True)
c = json.load(open(os.path.join(d, "cmd.json"), encoding="utf-8"))
e = dict(os.environ, **c["env"], TESTQ_OUT=res, TESTQ_STATE=o.state, PYTHONPATH=os.pathsep.join([os.path.abspath(o.checkout), os.environ.get("PYTHONPATH", "")]).rstrip(os.pathsep), PYTHONUTF8="1", UNSLOTH_DISABLE_STATISTICS="1",
         UNSLOTH_DISABLE_AUTO_UPDATES="1", UNSLOTH_COMPILE_LOCATION=os.path.join(res, "compiled"), PATH=os.path.dirname(sys.executable) + os.pathsep + os.environ["PATH"])
gpu = "import torch; print(torch.__version__, torch.version.hip, getattr(torch.cuda.get_device_properties(0), 'gcnArchName', '?') if torch.cuda.is_available() else 'no GPU')"
r = dict(gpu=subprocess.run([sys.executable, "-c", gpu], env=e, capture_output=True, text=True, timeout=600).stdout.strip()[-200:])
if sys.platform == "win32" and importlib.util.find_spec("triton") is None:  # Studio brings it, the zoo's install does not; AMD's index has only the Linux wheels
    x = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "triton-windows>=3.8,<3.9"], capture_output=True, text=True, timeout=900)
    r["triton"] = "installed for this test" if x.returncode == 0 else "NOT installed: " + x.stderr.strip()[-300:]
t, log = time.time(), os.path.join(res, "log.txt")
with open(log, "wb") as f:
    try:
        r["rc"] = subprocess.run([sys.executable, "-u", c["script"], *c["args"]] if c.get("script") else c["cmd"], shell=not c.get("script"), cwd=d, env=e, stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT, timeout=60 * o.limit).returncode
    except subprocess.TimeoutExpired:
        r["rc"] = 124
r.update(minutes=round((time.time() - t) / 60, 2), tail=open(log, encoding="utf-8", errors="replace").read()[-3000:])
json.dump(r, open(o.out, "w", encoding="utf-8"))
