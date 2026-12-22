#!/usr/bin/env python3
"""Observe real Studio training through its worker entry point (run_training_process) on the GPU:
GRPO on several answer-column shapes, plus an SFT run with "train on responses only".
Each case is its own process. Only observations; criteria/studio_grpo_answers.py judges."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

MODEL = "unsloth/gemma-3-270m-it"
CASES = {
    "plain": ("4", "4"),
    "messages": ([{"role": "assistant", "content": "4"}], "4"),
    "list": (["4", "four"], "4"),
    "numbers": ([4, 5], "4"),
    "trivia": ({"aliases": ["four"], "value": "4"}, "4"),
    "squad": ({"text": ["4", "four"], "answer_start": [0, 0]}, "4"),
}


def child(case: str, checkout: str, out: Path) -> int:
    home = Path(tempfile.mkdtemp(prefix = f"studio_{case}_", dir = out.parent))
    os.environ.update(UNSLOTH_STUDIO_HOME = str(home), WANDB_MODE = "disabled")
    backend = Path(checkout) / "studio" / "backend"
    for p in (str(checkout), str(backend)):
        if p in sys.path:
            sys.path.remove(p)
        sys.path.insert(0, p)
    obs: dict = {"case": case, "answers": [], "gold": [], "losses": [], "rl": []}
    try:
        from core.training import grpo

        obs["grpo_file"] = grpo.__file__
        real, gold = grpo.build_reward_functions, CASES.get(case, (None, None))[1]

        def build(rewards):
            funcs, weights = real(rewards)

            def wrap(f):
                def g(prompts = None, completions = None, **kw):
                    if f.__name__ == "exact_match":
                        obs["answers"] = sorted(set(obs["answers"]) | {repr(a) for a in kw["answer"]})
                        said = [[{"role": "assistant", "content": gold}]] * len(completions)
                        obs["gold"] += [float(x) for x in f(completions = said, answer = kw["answer"])]
                    return f(prompts = prompts, completions = completions, **kw)

                g.__name__ = g.__qualname__ = f.__name__
                return g

            return [wrap(f) for f in funcs], weights

        grpo.build_reward_functions = build
        if "core.training.trainer" in sys.modules:
            sys.modules["core.training.trainer"].build_reward_functions = build
        from core.training.training import _build_training_worker_config
        from models.training import TrainingStartRequest

        data = home / "assets" / "datasets" / "uploads" / f"{case}.jsonl"
        data.parent.mkdir(parents = True, exist_ok = True)
        common = dict(model_name = MODEL, local_datasets = [str(data)], load_in_4bit = False, max_seq_length = 512,
                      num_epochs = 0, batch_size = 2, gradient_accumulation_steps = 1, learning_rate = "2e-4", lora_r = 8,
                      lora_alpha = 16, save_steps = 10_000, random_seed = 3407, warmup_steps = 0)
        if case == "sft":
            rows = [{"messages": [{"role": "system", "content": "You are the canary bot."},
                                  {"role": "user", "content": f"Question {i}: what is the canary?"},
                                  {"role": "assistant", "content": "__CANARY__"}]} for i in range(16)]
            req = TrainingStartRequest(training_type = "LoRA/QLoRA", format_type = "chatml", max_steps = 5,
                                       train_on_completions = True, **common)
        else:
            rows = [{"question": f"What is {i} + {4 - i}?", "answer": CASES[case][0]} for i in range(4)] * 2
            # The length penalty differs per completion, so the loss is not trivially zero.
            req = TrainingStartRequest(training_type = "GRPO", format_type = "auto", max_steps = 3, eval_steps = 0,
                grpo = {"num_generations": 2, "max_completion_length": 24, "rewards": [
                    {"type": "exact_match"}, {"type": "numeric_match"},
                    {"type": "length_penalty", "target_chars": 60}]}, **common)
        data.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding = "utf-8")
        config = _build_training_worker_config(req.model_dump())
        config.update(output_dir = str(home / "outputs" / "run"), allow_external_output_dir = True)

        import queue

        from core.training.worker import run_training_process

        events, t0 = queue.Queue(), time.monotonic()
        run_training_process(event_queue = events, stop_queue = queue.Queue(), config = config)
        obs["wall_s"] = round(time.monotonic() - t0, 1)
        while not events.empty():
            e = events.get()
            kind = e.get("type")
            if kind == "progress" and e.get("loss") is not None and e.get("step"):
                obs["losses"].append([e["step"], float(e["loss"])])
            elif kind == "error":
                obs["error"] = str(e.get("error"))[:1500] + "\n" + str(e.get("stack") or "")[-2500:]
            elif kind == "complete":
                obs["complete"] = True
        obs["adapter_bytes"] = sum(p.stat().st_size for p in home.rglob("adapter_model.safetensors"))
        import torch
        import unsloth

        props = torch.cuda.get_device_properties(0)
        obs.update(hip = torch.version.hip, torch = torch.__version__, arch = getattr(props, "gcnArchName", ""),
                   gpu = props.name, peak_mib = round(torch.cuda.max_memory_allocated() / 2**20, 1),
                   bf16 = bool(unsloth.is_bfloat16_supported()), unsloth_file = unsloth.__file__)
    except BaseException:
        obs["error"] = (obs.get("error") or "") + traceback.format_exc()[-3000:]
    out.write_text(json.dumps(obs, indent = 2, default = str), encoding = "utf-8")
    sys.stdout.flush()
    os._exit(0)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True)
    ap.add_argument("--out", required = True, type = Path)
    ap.add_argument("--case")
    args = ap.parse_args()
    checkout = str(Path(args.checkout).resolve())
    if args.case:
        return child(args.case, checkout, args.out)
    args.out.parent.mkdir(parents = True, exist_ok = True)
    result = {}
    for case in [*CASES, "sft"]:
        part = args.out.parent.resolve() / f"{args.state}_{case}.json"
        cmd = [sys.executable, str(Path(__file__).resolve()), "--state", args.state, "--checkout", checkout,
               "--out", str(part), "--case", case]
        try:
            run = subprocess.run(cmd, timeout = 1200, capture_output = True, text = True, encoding = "utf-8", errors = "replace")
            log, rc = (run.stdout + run.stderr)[-3000:], run.returncode
        except subprocess.TimeoutExpired:
            log, rc = "timed out after 1200 s", -1
        obs = json.loads(part.read_text(encoding = "utf-8")) if part.is_file() else {"error": f"no output, rc {rc}\n{log}"}
        if obs.get("error"):
            obs["log_tail"] = log
        result[case] = obs
        print(args.state, case, json.dumps({k: obs.get(k) for k in ("answers", "losses", "complete", "peak_mib", "error")}), flush = True)
    args.out.write_text(json.dumps({"cases": result}, indent = 2), encoding = "utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
