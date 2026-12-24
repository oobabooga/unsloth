#!/usr/bin/env python3
"""Observes generate / SFT / GRPO of a tiny Qwen3 with lm_head on the card and in RAM, both loaders; the head state also gets the zoo patch. criteria/head_ram.py judges."""
import argparse, json, os, re, subprocess, sys, tempfile, urllib.request, tarfile
from pathlib import Path
ap = argparse.ArgumentParser()
ap.add_argument("--state", required=True); ap.add_argument("--checkout", required=True); ap.add_argument("--out", required=True, type=Path); ap.add_argument("--zoo-sha", default=""); ap.add_argument("--zoo-dir", default="")
a = ap.parse_args(); H = Path(__file__).resolve().parent / "headram"; ck = Path(a.checkout).resolve(); out = a.out.resolve(); W = Path(tempfile.mkdtemp(prefix=f"hr_{a.state}_", dir=str(out.parent)))
obs = {"state": a.state, "checkout": str(ck), "arms": {}}
zoo = Path(a.zoo_dir) if a.zoo_dir else W / "zoo"
if not a.zoo_dir:
    t = W / "zoo.tgz"; urllib.request.urlretrieve(f"https://codeload.github.com/unslothai/unsloth-zoo/tar.gz/{a.zoo_sha}", t)
    with tarfile.open(t) as z: z.extractall(W, filter="data")
    next(p for p in W.iterdir() if p.is_dir() and p.name.startswith("unsloth-zoo-")).rename(zoo); t.unlink()
    v = re.search(r'__version__ *= *"([^"]+)"', (zoo / "unsloth_zoo/__init__.py").read_text(encoding="utf-8")).group(1); i = zoo / f"unsloth_zoo-{v}.dist-info"; i.mkdir(); (i / "METADATA").write_text(f"Metadata-Version: 2.1\nName: unsloth_zoo\nVersion: {v}\n", encoding="utf-8")
    if a.state == "head": subprocess.run(["git", "apply", str(H / "fix_zoo.patch")], cwd=zoo, check=True, env=dict(os.environ, GIT_CEILING_DIRECTORIES=str(W)))
obs["zoo_fixed"] = "accelerate keeps weights that do not fit" in (zoo / "unsloth_zoo/patching_utils.py").read_text(encoding="utf-8")
for where in ("ram", "card"):
    for api in ("fast", "model"):
        n = f"{where}_{api}"; j = W / f"{n}.json"
        E = dict(os.environ, PYTHONPATH=os.pathsep.join([str(ck), str(zoo)]), UNSLOTH_DISABLE_STATISTICS="1", UNSLOTH_DISABLE_AUTO_UPDATES="1", PYTHONUNBUFFERED="1", TQDM_DISABLE="1", WANDB_MODE="disabled", TOKENIZERS_PARALLELISM="false", UNSLOTH_COMPILE_LOCATION=str(W / ("c_" + n)))
        try: p = subprocess.run([sys.executable, "-u", str(H / "run.py"), where, api, str(j), str(W / "m"), str(H / "tok")], cwd=W, env=E, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=900); rc, t = p.returncode, p.stdout.decode("utf-8", "replace")
        except subprocess.TimeoutExpired as x: rc, t = "timeout", (x.stdout or b"").decode("utf-8", "replace")
        obs["arms"][n] = dict(rc=rc, r=json.loads(j.read_text()) if j.exists() else None, tail=t[-900:] if rc else ""); out.write_text(json.dumps(obs, indent=1, default=str), encoding="utf-8"); print(a.state, n, rc, json.dumps(obs["arms"][n]["r"])[:1500], flush=True)
