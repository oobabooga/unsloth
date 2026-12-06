#!/usr/bin/env python3
"""AW5 G811 cell: one Studio training run through core.training.worker.run_training_process (in process, as the
Studio parity test drives it). Qwen3-0.6B 16-bit LoRA SFT, --steps steps, batch 2 x GA 4, packing off.
TORCHDYNAMO_DISABLE comes from the caller's environment (unset = the worker's Windows ROCm blanket disable applies;
"0" = the worker leaves it, so dynamo stays on unless the MSVC toolchain gate turns it off).
Observes only: JSON to --out (step timestamps, losses, grad norms, peaks, dynamo counters, env decisions).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import queue
import statistics
import sys
import time
import traceback
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--out", required = True, type = Path)
ap.add_argument("--model", required = True)
ap.add_argument("--backend", required = True)
ap.add_argument("--workdir", required = True, type = Path)
ap.add_argument("--steps", type = int, default = 30)
ap.add_argument("--rows", type = int, default = 320)
args = ap.parse_args()

res: dict = {"argv": sys.argv[1:], "ok": False, "stage": "start",
             "env_in": {k: os.environ.get(k) for k in ("TORCHDYNAMO_DISABLE", "TORCH_COMPILE_DISABLE", "UNSLOTH_COMPILE_DISABLE",
                                                         "TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR", "TORCH_LOGS")}}


def dump():
    args.out.write_text(json.dumps(res, indent = 1, default = repr), encoding = "utf-8")


WORDS = ("the model learns to answer short questions about science history geography cooking music sport travel "
         "language mathematics weather animals plants rivers mountains cities oceans planets numbers colors").split()


def write_dataset(path: Path, n: int) -> None:
    import random
    rng = random.Random(3407)
    with open(path, "w", encoding = "utf-8") as f:
        for i in range(n):
            q = " ".join(rng.choice(WORDS) for _ in range(rng.randint(8, 24))) + "?"
            a = " ".join(rng.choice(WORDS) for _ in range(rng.randint(60, 260))) + "."
            f.write(json.dumps({"messages": [{"role": "user", "content": f"Question {i}: {q}"},
                                             {"role": "assistant", "content": a}]}) + "\n")


class TimedQueue(queue.Queue):
    def put(self, item, *a, **k):
        if isinstance(item, dict):
            item = dict(item)
            item["_t"] = time.perf_counter()
        return super().put(item, *a, **k)


def main() -> None:
    args.workdir.mkdir(parents = True, exist_ok = True)
    backend = str(Path(args.backend).resolve())
    if backend not in sys.path:
        sys.path.insert(0, backend)
    ds = args.workdir / "train.jsonl"
    write_dataset(ds, args.rows)
    res["stage"] = "config"
    dump()
    from core.training.training import _apply_cache_pins, _build_training_worker_config
    from core.training.provenance import initialize_resource_provenance
    config = _build_training_worker_config({
        "model_name": args.model, "training_type": "LoRA/QLoRA", "hf_token": "", "load_in_4bit": False,
        "max_seq_length": 1024, "local_datasets": [str(ds)], "format_type": "auto", "num_epochs": 1,
        "max_steps": args.steps, "batch_size": 2, "gradient_accumulation_steps": 4, "warmup_steps": 2,
        "random_seed": 3407, "packing": False, "train_on_completions": True, "output_dir": "aw5_run",
    })
    _apply_cache_pins(config)
    initialize_resource_provenance(config)
    res["config_subset"] = {k: config.get(k) for k in ("model_name", "load_in_4bit", "max_seq_length", "batch_size",
                                                         "gradient_accumulation_steps", "max_steps", "packing", "optim",
                                                         "lora_r", "use_gradient_checkpointing")}
    events, stops = TimedQueue(), queue.Queue()
    from core.training.worker import run_training_process
    res["stage"] = "train"
    dump()
    t0 = time.perf_counter()
    run_training_process(event_queue = events, stop_queue = stops, config = config)
    res["wall_s"] = round(time.perf_counter() - t0, 2)
    seen = []
    while True:
        try:
            seen.append(events.get_nowait())
        except queue.Empty:
            break
    errors = [e for e in seen if e.get("type") == "error"]
    complete = [e for e in seen if e.get("type") == "complete"]
    prog = [e for e in seen if e.get("type") == "progress" and (e.get("step") or 0) > 0
            and isinstance(e.get("loss"), (int, float))]
    last = {}
    for e in prog:
        last[e["step"]] = e
    steps = sorted(last)
    res["steps_seen"] = len(steps)
    res["losses"] = [last[s]["loss"] for s in steps]
    res["grad_norms"] = [last[s].get("grad_norm") for s in steps]
    ts = [last[s]["_t"] for s in steps]
    dts = [b - a for a, b in zip(ts, ts[1:])]
    res["step_dts"] = [round(x, 4) for x in dts]
    # step k's dt = ts[k] - ts[k-1]; steady state = steps 6.. (dts index 4..)
    steady = dts[4:] if len(dts) > 6 else dts
    res["s_per_step"] = round(statistics.median(steady), 4) if steady else None
    res["s_per_step_mean"] = round(statistics.fmean(steady), 4) if steady else None
    res["first5_s"] = round(ts[4] - t0, 2) if len(ts) > 4 else None
    res["train_span_s"] = round(ts[-1] - ts[0], 2) if len(ts) > 1 else None
    res["elapsed_seconds_last"] = last[steps[-1]].get("elapsed_seconds") if steps else None
    res["memory_peaks_last"] = last[steps[-1]].get("memory_peaks") if steps else None
    res["warnings"] = [str(e.get("message"))[:300] for e in seen if e.get("type") == "warning"][:20]
    res["statuses"] = [str(e.get("status_message"))[:200] for e in seen if e.get("type") == "status"][:40]
    res["finite"] = all(isinstance(x, (int, float)) and math.isfinite(x) for x in res["losses"]) if res["losses"] else None
    if errors:
        res["error"] = str(errors[-1].get("error"))[:2000]
        res["traceback"] = str(errors[-1].get("stack"))[-3000:]
    res["complete"] = bool(complete)
    res["complete_event"] = {k: v for k, v in (complete[-1] if complete else {}).items() if k != "_t"}
    import torch
    res["env_after"] = {k: os.environ.get(k) for k in ("TORCHDYNAMO_DISABLE", "TORCH_COMPILE_DISABLE", "UNSLOTH_COMPILE_DISABLE")}
    try:
        import torch._dynamo as dyn
        from torch._dynamo.utils import counters
        res["dynamo_config_disable"] = bool(dyn.config.disable)
        res["dynamo_counters"] = {k: dict(v) for k, v in counters.items() if k in ("stats", "frames", "graph_break", "recompiles", "inductor")}
        res["graph_break_reasons"] = sorted(str(k)[:200] for k in (counters.get("graph_break") or {}).keys())[:20]
    except Exception as e:  # noqa: BLE001
        res["dynamo_error"] = repr(e)
    res["peak_alloc_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 3)
    res["peak_reserved_gb"] = round(torch.cuda.max_memory_reserved() / 2**30, 3)
    import transformers, trl, peft
    import unsloth, unsloth_zoo
    res["versions"] = dict(torch = torch.__version__, hip = torch.version.hip, transformers = transformers.__version__,
                           trl = trl.__version__, peft = peft.__version__,
                           unsloth_file = str(Path(unsloth.__file__).resolve()),
                           zoo_file = str(Path(unsloth_zoo.__file__).resolve()),
                           worker_file = str(Path(sys.modules["core.training.worker"].__file__).resolve()))
    try:
        import importlib.metadata as m
        res["versions"]["triton_windows"] = m.version("triton-windows")
    except Exception:  # noqa: BLE001
        pass
    res["ok"] = bool(complete) and not errors and res["steps_seen"] >= args.steps
    res["stage"] = "done" if res["ok"] else "train_failed"


try:
    main()
except BaseException as exc:  # noqa: BLE001
    res["error"] = f"{type(exc).__name__}: {exc}"[:2000]
    res["traceback"] = traceback.format_exc(limit = 30)[-4000:]
dump()
sys.stdout.flush()
sys.stderr.flush()
os._exit(0)
