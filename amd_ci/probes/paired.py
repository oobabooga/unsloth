import argparse
import json
import os
import sys
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--state")
p.add_argument("--out", type=Path)
p.add_argument("--checkout")
args = p.parse_args()
folder = Path(__file__).resolve().parent
sys.path.insert(0, str(folder.parent / "lib"))
from differential import run_probe
import unsloth
assert Path(unsloth.__file__).resolve().is_relative_to(Path(args.checkout).resolve())
checkouts = json.loads(os.environ["AMD_CI_STATE_CHECKOUTS"])
o = dict(checkout=args.checkout, runs=[])
if args.state == "head":
    for i, state in enumerate(["base"] * 3 + ["base", "head", "head", "base"] * 3):
        out = args.out.parent / f"trial{i}"
        out.mkdir(exist_ok=True)
        os.environ.update(TORCHINDUCTOR_CACHE_DIR=str(out.resolve()/"inductor"),
                          UNSLOTH_COMPILE_LOCATION=str(out.resolve()/"compiled"),
                          UNSLOTH_LORA_FOLD_GENERATE="0", TORCHINDUCTOR_COMPILE_THREADS="1")
        result = run_probe(folder / "trial.py", state, checkouts[state], out, sys.executable, [], checkouts=checkouts)
        o["runs"].append(result)
        args.out.write_text(json.dumps(o), encoding="utf-8")
        if result["_probe_rc"] or result.get("_wrong_tree") or result.get("_origin_check_failed"):
            break
args.out.write_text(json.dumps(o), encoding="utf-8")
