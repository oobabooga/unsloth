#!/usr/bin/env python3
"""Probe: train a tiny fp8-int4 QAT model on this GPU (LoRA, full), export it with save_pretrained_torchao,
reload it in a new process and compare it with the model that was trained. Observes only."""
import argparse, json, os, re, subprocess, sys, tempfile
from pathlib import Path

STEPS = str(Path(__file__).resolve().with_name("fp8int4_steps.py"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required=True); ap.add_argument("--checkout", required=True)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    root = tempfile.mkdtemp(prefix=f"fp8int4_{a.state}_", dir=os.environ.get("RUNNER_TEMP"))
    env = dict(os.environ, PR25185_ROOT=root, PR25185_TREE=a.checkout, UNSLOTH_DISABLE_STATISTICS="1", TOKENIZERS_PARALLELISM="false")
    paths = [a.checkout]
    obs = {}

    def py(*args, timeout=1500):
        e = dict(env, PYTHONPATH=os.pathsep.join(paths + [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p]))
        return subprocess.run([sys.executable, *args], env=e, cwd=root, text=True, capture_output=True, timeout=timeout)

    facts = ("import json,torch,inspect,importlib.metadata as m;from torchao.quantization import Int4Tensor as I;"
             "print('FACTS '+json.dumps(dict(torch=torch.__version__,hip=torch.version.hip,gpu=torch.cuda.is_available(),"
             "arch=torch.cuda.get_device_properties(0).gcnArchName if torch.cuda.is_available() else None,"
             "transformers=m.version('transformers'),torchao=m.version('torchao'),"
             "plain='activation_dtype' in inspect.signature(I.__new__).parameters)))")

    def read_facts():
        r = py("-c", facts)
        line = next((l for l in r.stdout.splitlines() if l.startswith("FACTS ")), None)
        return json.loads(line[6:]) if line else {"error": r.stderr[-1500:]}
    first = read_facts()
    obs["installed"] = first
    if not first.get("plain"):
        target = os.path.join(root, "torchao018")
        r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "--target", target, "torchao==0.18.0"], text=True, capture_output=True)
        if r.returncode:
            r = subprocess.run(["uv", "pip", "install", "-q", "--no-deps", "--target", target, "torchao==0.18.0"], text=True, capture_output=True)
        obs["torchao_install"] = [r.returncode, r.stderr[-400:]]
        # The older torchao first: what a user with it is told.
        r = py("-c", f"import sys;sys.path.insert(0,{os.path.dirname(STEPS)!r});import fp8int4_steps as s;s.make_base({root + '/tiny'!r})")
        obs["make_base_old"] = r.returncode
        r = py(STEPS, "--worker", a.state, "full", f"{root}/old_full")
        obs["old_torchao"] = next((json.loads(l[7:]) for l in r.stdout.splitlines() if l.startswith("RESULT ")), {"error": r.stderr[-1500:]})
        obs["old_torchao_warned"] = "needs torchao 0.17 or newer" in (r.stderr + r.stdout)
        paths.append(target)
    obs["used"] = read_facts()
    r = py("-c", f"import sys;sys.path.insert(0,{os.path.dirname(STEPS)!r});import fp8int4_steps as s;s.make_base({root + '/tiny'!r})")
    if r.returncode:
        obs["make_base_error"] = r.stderr[-1500:]
    for mode in ("noqat", "full_noqat"):
        r = py(STEPS, "--worker", a.state, mode, f"{root}/ctl_{mode}")
        obs["control_" + mode] = next((json.loads(l[7:]) for l in r.stdout.splitlines() if l.startswith("RESULT ")), {"crash": r.stderr[-2500:]})
    for mode in ("lora", "full", "fullplain"):
        out = f"{root}/out_{mode}"
        r = py(STEPS, "--worker", a.state, mode, out)
        rec = next((json.loads(l[7:]) for l in r.stdout.splitlines() if l.startswith("RESULT ")), None)
        obs[mode] = rec or {"crash": r.stderr[-2500:]}
        if rec and rec.get("export") == "OK":
            r = py(STEPS, "--check", a.state, mode, out)
            obs[mode]["check"] = next((json.loads(l[6:]) for l in r.stdout.splitlines() if l.startswith("CHECK ")), {"crash": r.stderr[-2500:]})
    a.out.write_text(json.dumps(obs, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
