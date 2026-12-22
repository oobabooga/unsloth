#!/usr/bin/env python3
"""Probe: real Studio SFT and DPO training on the GPU with TensorBoard on; where do the events land?"""

from __future__ import annotations

import argparse, json, os, sys, tempfile, traceback
from pathlib import Path

MODEL = "unsloth/gemma-3-270m-it"
STEPS = 12


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True, type = Path)
    ap.add_argument("--out", required = True, type = Path)
    args = ap.parse_args()
    out = args.out.resolve()
    obs: dict = {"state": args.state, "runs": {}}
    tmp = Path(tempfile.mkdtemp())
    os.environ["UNSLOTH_STUDIO_HOME"] = str(tmp / "studio")
    os.environ.pop("TENSORBOARD_LOGGING_DIR", None)
    backend = (args.checkout / "studio" / "backend").resolve()
    sys.path[:0] = [str(backend), str(args.checkout.resolve())]
    os.chdir(backend)
    try:
        import unsloth  # noqa: F401
        import torch, transformers, trl
        import core.training.trainer as tmod
        from utils.paths import tensorboard_root

        obs.update(
            trainer_file = tmod.__file__, unsloth_file = unsloth.__file__, hip = torch.version.hip,
            gpu = torch.cuda.is_available() and torch.cuda.get_device_name(0),
            transformers = transformers.__version__, trl = trl.__version__,
        )
        root = Path(tensorboard_root())
        sft = tmp / "studio" / "sft.jsonl"
        sft.parent.mkdir(parents = True, exist_ok = True)
        chat = lambda i: [{"role": "user", "content": f"Question {i}: what is {i} plus {i}?"},
                          {"role": "assistant", "content": f"The answer is {2 * i}."}]
        sft.write_text("".join(json.dumps({"messages": chat(i)}) + "\n" for i in range(48)), encoding = "utf-8")
        dpo = tmp / "studio" / "dpo.jsonl"
        dpo.write_text("".join(json.dumps({"prompt": f"What is {i} plus {i}?", "chosen": f"{2 * i}",
                                           "rejected": f"{2 * i + 1}"}) + "\n" for i in range(48)), encoding = "utf-8")
        seen: set = set()

        def events():
            return {str(p.parent) for p in tmp.rglob("events.out.tfevents.*")}

        def run(name, data, tensorboard_dir, preference = None):
            rec = obs["runs"][name] = {}
            try:
                t = tmod.UnslothTrainer()
                rec["loaded"] = bool(t.load_model(MODEL, max_seq_length = 512, load_in_4bit = False))
                rec["prepared"] = bool(t.prepare_model_for_training(lora_r = 8, lora_alpha = 16))
                ds = t.load_and_format_dataset(None, local_datasets = [str(data)], preference = preference)
                ds, ev = ds if isinstance(ds, tuple) else (ds, None)
                torch.cuda.reset_peak_memory_stats()
                extra = {"preference": preference} if preference else {}
                rec["started"] = bool(t.start_training(
                    ds, output_dir = str(tmp / "studio" / "outputs" / name), max_steps = STEPS, batch_size = 2,
                    gradient_accumulation_steps = 1, warmup_steps = 0, packing = False,
                    train_on_completions = False, max_seq_length = 512, enable_tensorboard = True,
                    tensorboard_dir = tensorboard_dir, **extra))
                if t.training_thread is not None:
                    t.training_thread.join(900)
                p = t.get_training_progress()
                rec.update(error = p.error, completed = p.is_completed, status = p.status_message)
                hist = t.trainer.state.log_history if getattr(t, "trainer", None) else []
                rec["losses"] = [round(h["loss"], 4) for h in hist if "loss" in h]
                rec["train_runtime"] = next((h["train_runtime"] for h in hist if "train_runtime" in h), None)
                rec["peak_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 3)
            except Exception as e:  # noqa: BLE001
                rec["exception"] = f"{type(e).__name__}: {e}"[:400]
                rec["traceback"] = traceback.format_exc()[-1500:]
            now = events()
            rec["event_dirs"] = sorted(os.path.relpath(d, tmp / "studio") for d in now - seen)
            rec["in_chosen"] = str(root / "chosen" / name) in now
            seen.update(now)

        run("warmup", sft, "chosen/warmup")
        run("sft", sft, "chosen/sft")
        run("sft_no_folder", sft, "")
        run("sft_no_folder_2", sft, "")
        dirs = [obs["runs"][n]["event_dirs"] for n in ("sft_no_folder", "sft_no_folder_2")]
        obs["runs"]["sft_no_folder"]["own_subfolders"] = (
            all(len(d) == 1 and Path(d[0]).parent == Path("runs") for d in dirs) and dirs[0] != dirs[1])
        run("dpo", dpo, "chosen/dpo", {"method": "dpo", "beta": 0.1})
    except Exception as e:  # noqa: BLE001
        obs["setup_error"] = f"{type(e).__name__}: {e}"[:600]
        obs["setup_traceback"] = traceback.format_exc()[-2500:]
    out.write_text(json.dumps(obs, indent = 2, default = str), encoding = "utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
