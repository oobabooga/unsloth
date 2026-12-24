#!/usr/bin/env python3
"""Observes generation and two GRPO steps of DeepSeek-V4.1 (a tiny model and 8 real layers with 16 experts each) on this state's tree. criteria/dsv41_cache.py judges."""
import argparse, json, os, re, shutil, subprocess, sys, tempfile, urllib.request, tarfile
from pathlib import Path
ap = argparse.ArgumentParser()
ap.add_argument("--state", required=True); ap.add_argument("--checkout", required=True); ap.add_argument("--out", required=True, type=Path)
ap.add_argument("--zoo-sha", default=""); ap.add_argument("--zoo-dir", default=""); ap.add_argument("--slice", default=""); ap.add_argument("--only", default=""); ap.add_argument("--gen-args", default="")
a = ap.parse_args(); H = Path(__file__).resolve().parent / "dsv41"; ck = Path(a.checkout).resolve(); out = a.out.resolve(); W = Path(tempfile.mkdtemp(prefix=f"ds_{a.state}_", dir=str(out.parent)))
obs = {"state": a.state, "checkout": str(ck), "arms": {}}
save = lambda: out.write_text(json.dumps(obs, indent=1, default=str), encoding="utf-8")
zoo = Path(a.zoo_dir) if a.zoo_dir else W / "zoo"
if not a.zoo_dir:
    t = W / "zoo.tgz"; urllib.request.urlretrieve(f"https://codeload.github.com/unslothai/unsloth-zoo/tar.gz/{a.zoo_sha}", t)
    with tarfile.open(t) as z: z.extractall(W, filter="data")
    next(p for p in W.iterdir() if p.is_dir() and p.name.startswith("unsloth-zoo-")).rename(zoo); t.unlink()
    v = re.search(r'__version__ *= *"([^"]+)"', (zoo / "unsloth_zoo/__init__.py").read_text(encoding="utf-8")).group(1); i = zoo / f"unsloth_zoo-{v}.dist-info"; i.mkdir(); (i / "METADATA").write_text(f"Metadata-Version: 2.1\nName: unsloth_zoo\nVersion: {v}\n", encoding="utf-8")
sl = Path(a.slice) if a.slice else out.parent / "t16"
if not (sl / "verify.json").exists():
    p = subprocess.run([sys.executable, str(H / "mkslice.py"), "--out", str(sl), "--experts", "16", "--threads", "8"], capture_output=True, text=True, timeout=3000, env=dict(os.environ, HF_DOWNLOAD_OK="1")); obs["slice"] = [p.returncode, (p.stdout + p.stderr)[-1200:]]; save()
obs["verify"] = (sl / "verify.json").read_text(encoding="utf-8")[-800:] if (sl / "verify.json").exists() else None
B = {"UNSLOTH_DSV41_FP4_EXPERTS": "bf16"}; T = str(H / "tiny"); S = str(sl)
ARMS = [("tiny_mxfp4_fp32", T, "--dtype float32 --reps 1", {}), ("tiny_bf16_fp32", T, "--dtype float32 --reps 1", B), ("real_mxfp4_fp32", S, "--dtype float32 --reps 1", {})]
if a.state == "head": ARMS += [("real_mxfp4", S, "--reps 2", {}), ("real_offload6", S, "--offload 6 --reps 2", {}), ("grpo_mxfp4", S, "release", {}), ("real_bf16", S, "--reps 2", B), ("grpo_bf16", S, "bf16", {}), ("real_eager", S, "--reps 1 --logits 0", {"UNSLOTH_COMPILE_DISABLE": "1"})]
for n, m, x, ev in ARMS:
    if a.only and n not in a.only.split(","): continue
    j = W / f"{n}.json"; env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(ck), str(zoo)]), UNSLOTH_DISABLE_STATISTICS="1", UNSLOTH_DISABLE_AUTO_UPDATES="1", PYTHONUNBUFFERED="1", TQDM_DISABLE="1", WANDB_MODE="disabled", TOKENIZERS_PARALLELISM="false",
        UNSLOTH_COMPILE_LOCATION=str(W / f"cc_{n}"), FDS_NEW=os.environ.get("FDS_NEW", "64"), **ev)
    c = [str(H / "cell.py"), "--path", m, "--fmt", x, "--do", "grpo_on,grpo_off", "--work", str(W / "o")] if n.startswith("grpo") else [str(H / "gencache.py"), "--path", m, *x.split(), "--new", "64", *a.gen_args.split()]
    try: p = subprocess.run([sys.executable, "-u", *c, "--out", str(j)], cwd=W, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=1500); rc, log = p.returncode, p.stdout.decode("utf-8", "replace")
    except subprocess.TimeoutExpired as e: rc, log = "timeout", (e.stdout or b"").decode("utf-8", "replace")
    (out.parent / f"{a.state}_{n}.log").write_text(log, encoding="utf-8")
    try: r = json.loads(j.read_text(encoding="utf-8"))
    except Exception as e: r = {"error": repr(e)}
    r["rc"] = rc; r["tail"] = log[-1800:] if rc or "error" in r else ""; obs["arms"][n] = r; save(); print(a.state, n, rc, flush=True)
    shutil.rmtree(W / "o", ignore_errors=True)
shutil.rmtree(W, ignore_errors=True); save()
