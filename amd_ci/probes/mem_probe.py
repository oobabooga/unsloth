"""Does a step get slower, or host memory larger, over 400 steps? Runs pile2.py's phases, Unsloth and plain TRL in turns; base and head are the two repeats."""
import argparse, json, os, subprocess, sys
ap = argparse.ArgumentParser()
for a in ("--state", "--checkout", "--out"): ap.add_argument(a, required = True)
a, _ = ap.parse_known_args()
here = os.path.dirname(os.path.abspath(__file__))
raw = os.path.join(os.path.dirname(os.path.abspath(a.out)), "raw_" + a.state)
os.makedirs(raw, exist_ok = True)
# The versions of the T4 run, beside the Studio venv's own (--no-deps: its ROCm torch stays), found after the checkout on PYTHONPATH.
tgt = os.path.join(os.environ.get("RUNNER_TEMP", raw), "newer_" + a.state)
PINS = ["-r", os.path.join(here, "newer.txt")]
for cmd in (["uv", "pip", "install", "--python", sys.executable], [sys.executable, "-m", "pip", "install"]):
    try: inst = subprocess.run(cmd + ["--target", tgt, "--no-deps"] + PINS, capture_output = True, text = True)
    except OSError as e: continue
    if inst.returncode == 0: break
os.environ["PYTHONPATH"] = os.pathsep.join([x for x in os.environ.get("PYTHONPATH", "").split(os.pathsep) if x] + [tgt])
chk = subprocess.run([sys.executable, "-c", "import trl, transformers, peft, accelerate, datasets, torch, huggingface_hub, tokenizers; from trl import DPOTrainer; print(trl.__version__, transformers.__version__, peft.__version__, torch.__version__, huggingface_hub.__version__, tokenizers.__version__, trl.__file__)"], capture_output = True, text = True)
bnb = subprocess.run([sys.executable, "-c", "import torch, bitsandbytes as b\nl = b.nn.Linear4bit(64, 64, bias = False, quant_type = 'nf4', compute_dtype = torch.bfloat16).cuda()\n"
                      "x = torch.randn(4, 64, device = 'cuda', dtype = torch.bfloat16, requires_grad = True)\ny = l(x); y.sum().backward(); assert y.isfinite().all() and x.grad.isfinite().all(); print('BNB_OK', b.__version__)"],
                     capture_output = True, text = True)
obs = {"versions": (chk.stdout + chk.stderr)[-1500:], "runs": []}
for name, extra in [("ours:vsft:orig:1", {}), ("ours:vsft:orig:2", {})] + ([("ours:vsft:orig:3", {"UNSLOTH_GC_FREEZE": "0"})] if a.state == "base" else []):
    env = dict(os.environ, PILE_NO_SETUP = "1", PILE_OUT = raw, PILE_PHASES = name, P2_STEPS = "400", P2_4BIT = "1" if "BNB_OK" in bnb.stdout else "0", UNSLOTH_COMPILE_LOCATION = os.path.join(os.environ.get("RUNNER_TEMP", raw), "uc_" + a.state), **extra)
    subprocess.run([sys.executable, "-u", os.path.join(here, "pile2.py")], env = env, stdout = open(os.path.join(raw, "main.log"), "a"), stderr = subprocess.STDOUT)
    f = os.path.join(raw, name.replace(":", "_") + ".json"); d = json.load(open(f)) if os.path.exists(f) else {}
    m = {str(g): x["VmRSS"] for g, x, _ in d.get("mem", [])}; st = [x[1] for x in d.get("steps", [])]; mid = lambda v: sorted(v)[len(v) // 2] if v else None
    obs["runs"].append({"extra": extra, "rss": {k: m.get(k) for k in ("20", "100", "200", "300", "400", "collected")}, "ms_first": mid(st[20:120]), "ms_last": mid(st[300:400]), "steps": len(st), "error": (d.get("error") or "")[-500:]})
json.dump(obs, open(a.out, "w"))
