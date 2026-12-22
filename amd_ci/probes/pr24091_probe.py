"""PR 24091 on transformers 5.27.1: caller cache reuse per state; decode timing base/head interleaved (head state)."""
import argparse, hashlib, io, json, os, re, shutil, subprocess, sys, urllib.request, zipfile
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--state"); ap.add_argument("--checkout"); ap.add_argument("--out", type = Path)
a = ap.parse_args()
HERE = Path(__file__).resolve().parent
ROOT = a.out.resolve().parent.parent.parent / "pr24091"
ROOT.mkdir(parents = True, exist_ok = True)
OV, V = ROOT / "ov", "5.27.1"
obs = {"state": a.state, "transformers": V}


def save():
    a.out.write_text(json.dumps(obs, indent = 1), encoding = "utf-8")


def find_uv():
    """uv on PATH, else the PyPI wheel's binary (sha256 checked): the runner's install keeps uv off PATH."""
    if shutil.which("uv"):
        return shutil.which("uv")
    dst = ROOT / "uv"
    if not dst.exists():
        meta = json.load(urllib.request.urlopen("https://pypi.org/pypi/uv/json", timeout = 60))
        f = next(u for u in meta["urls"] if "manylinux" in u["filename"] and u["filename"].endswith("x86_64.whl"))
        data = urllib.request.urlopen(f["url"], timeout = 300).read()
        assert hashlib.sha256(data).hexdigest() == f["digests"]["sha256"]
        z = zipfile.ZipFile(io.BytesIO(data))
        dst.write_bytes(z.read(next(n for n in z.namelist() if n.endswith("/scripts/uv"))))
        dst.chmod(0o755)
    return str(dst)


def overlay():
    if (OV / "transformers").is_dir():
        return
    skip = re.compile(r"^(torch|nvidia|cuda|triton|numpy|setuptools|sympy|networkx|mpmath|jinja2|markupsafe|pandas|pyarrow)")
    uv = find_uv()
    src, req = ROOT / "r.in", ROOT / "r.txt"
    src.write_text(f"transformers=={V}\ntrl==1.20.0\npeft==0.20.0\naccelerate\n")
    env = {k: v for k, v in os.environ.items() if not k.endswith("CONSTRAINT")}
    subprocess.run([uv, "pip", "compile", "-q", "--python", sys.executable, str(src), "-o", str(req)], check = True, env = env)
    pk = [l.split(";")[0].strip() for l in req.read_text().splitlines()
          if "==" in l and not l.lstrip().startswith("#") and not skip.match(l.strip().lower())]
    subprocess.run([uv, "pip", "install", "-q", "--python", sys.executable, "--target", str(OV), "--no-deps", *pk], check = True, env = env)


def work(script, tree, tag):
    d = ROOT / f"run_{tag}"; d.mkdir(exist_ok = True)
    env = dict(os.environ, PYTHONPATH = f"{tree}:{OV}", ARM_TREE = str(tree), TFV = V, PYTHONHASHSEED = "0",
               UNSLOTH_COMPILE_LOCATION = str(d / "cc"), TOKENIZERS_PARALLELISM = "false")
    env.pop("PR_W", None)
    p = subprocess.run([sys.executable, str(HERE / script)], cwd = d, env = env, capture_output = True, text = True, timeout = 1500)
    for l in p.stdout.splitlines():
        if l.startswith("RESULT "):
            return json.loads(l[7:])
    return {"FAILED": p.stdout[-800:] + p.stderr[-3000:]}


try:
    overlay()
    obs["check"] = work("pr24091_check_worker.py", a.checkout, a.state)
    save()
    if a.state == "head":  # one untimed pass: does the timing script run here
        trees = json.loads(os.environ["AMD_CI_STATE_CHECKOUTS"])
        obs["perf"] = {"base": [], "head": []}
        for arm in ["head"]:
            obs["perf"][arm].append(work("pr24091_perf_worker.py", trees[arm], "p" + arm)); save()
except Exception as e:
    obs["error"] = f"{type(e).__name__}: {e}"
save()
