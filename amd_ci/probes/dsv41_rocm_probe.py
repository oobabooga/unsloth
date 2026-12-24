#!/usr/bin/env python3
"""Observes, on this state's tree: the indexer's top-k against the CPU, and generate / SFT / GRPO of a tiny DeepSeek-V4.1. criteria/dsv41_rocm.py judges."""
import argparse, json, os, re, shutil, subprocess, sys, tempfile, urllib.request, tarfile
from pathlib import Path
ap = argparse.ArgumentParser()
ap.add_argument("--state", required=True); ap.add_argument("--checkout", required=True); ap.add_argument("--out", required=True, type=Path); ap.add_argument("--zoo-sha", default=""); ap.add_argument("--zoo-dir", default=""); ap.add_argument("--gen-args", default="")
a = ap.parse_args(); H = Path(__file__).resolve().parent / "dsv41"; ck = Path(a.checkout).resolve(); out = a.out.resolve(); W = Path(tempfile.mkdtemp(prefix=f"dr_{a.state}_", dir=str(out.parent)))
obs = {"state": a.state, "checkout": str(ck), "arms": {}}
save = lambda: out.write_text(json.dumps(obs, indent=1, default=str), encoding="utf-8")
zoo = Path(a.zoo_dir) if a.zoo_dir else W / "zoo"
if not a.zoo_dir:
    t = W / "zoo.tgz"; urllib.request.urlretrieve(f"https://codeload.github.com/unslothai/unsloth-zoo/tar.gz/{a.zoo_sha}", t)
    with tarfile.open(t) as z: z.extractall(W, filter="data")
    next(p for p in W.iterdir() if p.is_dir() and p.name.startswith("unsloth-zoo-")).rename(zoo); t.unlink()
    v = re.search(r'__version__ *= *"([^"]+)"', (zoo / "unsloth_zoo/__init__.py").read_text(encoding="utf-8")).group(1); i = zoo / f"unsloth_zoo-{v}.dist-info"; i.mkdir(); (i / "METADATA").write_text(f"Metadata-Version: 2.1\nName: unsloth_zoo\nVersion: {v}\n", encoding="utf-8")
E = dict(os.environ, PYTHONPATH=os.pathsep.join([str(ck), str(zoo)]), UNSLOTH_DISABLE_STATISTICS="1", UNSLOTH_DISABLE_AUTO_UPDATES="1", PYTHONUNBUFFERED="1", TQDM_DISABLE="1", WANDB_MODE="disabled", TOKENIZERS_PARALLELISM="false", FDS_NEW="16", DS_TOPK="plain")
def run(cmd, lim, **ev):
    try: p = subprocess.run([sys.executable, "-u", *cmd], cwd=W, env=dict(E, **ev), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=lim); return p.returncode, p.stdout.decode("utf-8", "replace")
    except subprocess.TimeoutExpired as x: return "timeout", (x.stdout or b"").decode("utf-8", "replace")
def line(t, k): l = [y for y in t.splitlines() if y.startswith(k + " ")]; return json.loads(l[0][len(k) + 1:]) if l else None
rc, t = run([str(H / "int64topk.py")], 900); obs["int64"] = dict(rc=rc, result=line(t, "INT64"), tail=t[-600:] if rc else ""); save()
rc, t = run([str(H / "diag.py")], 600, AMD_SERIALIZE_KERNEL="3"); obs["diag"] = dict(rc=rc, result=line(t, "DIAG"), last=[y for y in t.splitlines() if y.startswith(("AT ", "BAD "))][-4:]); save()
T = str(H / "tiny")
for n, c, ev in (("generate_fp32", [str(H / "gencache.py"), "--path", T, "--dtype", "float32", "--reps", "1", "--new", "32", *a.gen_args.split()], {}), ("train_mxfp4", [str(H / "cell.py"), "--path", T, "--fmt", "release", "--do", "sft,packed,grpo", "--seq", "128", "--steps", "3", "--work", str(W / "o")], {}),
                 ("train_bf16", [str(H / "cell.py"), "--path", T, "--fmt", "bf16", "--do", "sft,grpo", "--seq", "128", "--steps", "3", "--work", str(W / "o")], {})):
    j = W / f"{n}.json"; rc, log = run([*c, "--out", str(j)], 1200, UNSLOTH_COMPILE_LOCATION=str(W / f"cc_{n}"), **ev); (out.parent / f"{a.state}_{n}.log").write_text(log, encoding="utf-8")
    try: r = json.loads(j.read_text(encoding="utf-8"))
    except Exception as e: r = {"error": repr(e)}
    r["rc"] = rc; obs["arms"][n] = r; save(); print(a.state, n, rc, flush=True); shutil.rmtree(W / "o", ignore_errors=True)
shutil.rmtree(W, ignore_errors=True); save()
