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
B = {"UNSLOTH_DSV41_FP4_EXPERTS": "bf16"}; T = str(H / "tiny")
CN = {"UNSLOTH_DSV41_COMPILE_NEW_TOKENS": "1"}; COLD = "--bs 4 --reps 1 --logits 0 --new 128"
ARMS = [("tiny_mxfp4_fp32", T, "--dtype float32 --reps 1 --new 64", {}), ("tiny_bf16_fp32", T, "--dtype float32 --reps 1 --new 64", B)]
if a.state == "head": ARMS += [("cold_uncached", T, COLD + " --flags 0", {}), ("cold_cached", T, COLD + " --flags 1", {}), ("cold_cached_compiled", T, COLD + " --flags 1", CN), ("warm", T, "--new 8,32,128 --bs 1,2,4,3 --reps 2 --logits 0", {}), ("warm_compiled", T, "--new 8,32,128 --bs 1,2,4,3 --reps 2 --logits 0 --flags 1", CN)]
else: ARMS = []
PP = os.pathsep.join([str(ck), str(zoo)]); PICK = None; obs["diag"] = {}
for v in ("plain", "checked", "cpu"):
    e = dict(os.environ, PYTHONPATH=PP, DS_TOPK=v, AMD_SERIALIZE_KERNEL="3", UNSLOTH_DISABLE_STATISTICS="1")
    try: p = subprocess.run([sys.executable, "-u", str(H / "diag.py")], cwd=W, env=e, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=600); rc, t = p.returncode, p.stdout.decode("utf-8", "replace")
    except subprocess.TimeoutExpired as x: rc, t = "timeout", (x.stdout or b"").decode("utf-8", "replace")
    l = [y for y in t.splitlines() if y.startswith("DIAG ")]; d = json.loads(l[0][5:]) if l else None
    obs["diag"][v] = dict(rc=rc, result=d, last=[y for y in t.splitlines() if y.startswith(("AT ", "BAD "))][-4:], tail="" if l else t[-1500:]); save(); print("diag", v, rc, d, flush=True)
    if PICK is None and d and not d["topk_bad"] and not d["select_bad"]: PICK = v
obs["topk"] = PICK or "cpu"
for n, m, x, ev in ARMS:
    if a.only and n not in a.only.split(","): continue
    j = W / f"{n}.json"; env = dict(os.environ, PYTHONPATH=PP, DS_TOPK=obs['topk'], TORCHINDUCTOR_CACHE_DIR=str(W / f'ci_{n}'), TRITON_CACHE_DIR=str(W / f'ct_{n}'), UNSLOTH_DISABLE_STATISTICS="1", UNSLOTH_DISABLE_AUTO_UPDATES="1", PYTHONUNBUFFERED="1", TQDM_DISABLE="1", WANDB_MODE="disabled", TOKENIZERS_PARALLELISM="false",
        UNSLOTH_COMPILE_LOCATION=str(W / f"cc_{n}"), FDS_NEW=os.environ.get("FDS_NEW", "64"), **ev)
    c = [str(H / "cell.py"), "--path", m, "--fmt", x, "--do", "grpo_on,grpo_off", "--work", str(W / "o")] if n.startswith("grpo") else [str(H / "gencache.py"), "--path", m, *x.split(), *a.gen_args.split()]
    try: p = subprocess.run([sys.executable, "-u", *c, "--out", str(j)], cwd=W, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=1500); rc, log = p.returncode, p.stdout.decode("utf-8", "replace")
    except subprocess.TimeoutExpired as e: rc, log = "timeout", (e.stdout or b"").decode("utf-8", "replace")
    (out.parent / f"{a.state}_{n}.log").write_text(log, encoding="utf-8")
    try: r = json.loads(j.read_text(encoding="utf-8"))
    except Exception as e: r = {"error": repr(e)}
    r["rc"] = rc; r["tail"] = log[-1800:] if rc or "error" in r else ""; obs["arms"][n] = r; save(); print(a.state, n, rc, flush=True)
    shutil.rmtree(W / "o", ignore_errors=True)
shutil.rmtree(W, ignore_errors=True); save()
