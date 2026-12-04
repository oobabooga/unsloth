"""G565a: Studio's training path for a Hugging Face (safetensors) qwen4_moe model, headless.

Preflight as the UI / route asks it (model config, vision detection, latest-transformers upgrade offer and its install,
transformers tier), then the route's worker config and Studio's real training worker (run_training_process in a
spawned process). Writes --out JSON.

usage: studio_arm.py --backend-dir <u>/studio/backend --model M --data rows.jsonl --out out.json [--vision]
"""
import argparse, json, multiprocessing as mp, os, subprocess, sys, threading, time, traceback


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend-dir", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True, help="sharegpt jsonl (text) or a HF image dataset name (vision)")
    ap.add_argument("--vision", action="store_true")
    ap.add_argument("--steps", type=int, default=6)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--ga", type=int, default=2)
    ap.add_argument("--seq", type=int, default=1024)
    ap.add_argument("--load-in-4bit", type=int, default=1)
    ap.add_argument("--install-latest", action="store_true", help="accept the latest-transformers offer like the UI")
    ap.add_argument("--out", required=True)
    ap.add_argument("--timeout", type=int, default=3600)
    args = ap.parse_args()
    args.out = os.path.abspath(args.out)
    sys.path.insert(0, args.backend_dir)
    os.chdir(args.backend_dir)
    R = {"status": "init", "events": [], "preflight": {}}
    peak = {"gpu_used_mib": 0}

    def gpu_sampler():
        while True:
            try:
                o = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                   capture_output=True, text=True).stdout
                peak["gpu_used_mib"] = max(peak["gpu_used_mib"], int(o.split()[0]))
            except Exception:
                pass
            time.sleep(1)

    threading.Thread(target=gpu_sampler, daemon=True).start()
    P = R["preflight"]
    try:
        from utils.models import is_vision_model
        from utils.transformers_version import get_transformers_activation_tier, latest_venv_pinned_version
        from utils.transformers_latest import check_upgrade_for_model
        from core.training.training import _build_training_worker_config
        from core.training.worker import run_training_process

        P["base_env_transformers"] = subprocess.run([sys.executable, "-c", "import transformers; print(transformers.__version__)"],
                                                    capture_output=True, text=True).stdout.strip()
        try:
            P["is_vision_model"] = is_vision_model(args.model)
        except Exception as e:
            P["is_vision_model"] = f"ERR {type(e).__name__}: {e}"
        P["upgrade_offer"] = check_upgrade_for_model(args.model)
        P["tier_before"] = get_transformers_activation_tier(args.model)
        print("PREFLIGHT", json.dumps(P, default=str), flush=True)
        if args.install_latest and P["upgrade_offer"]:
            from utils.transformers_latest import install_latest_transformers
            ver = P["upgrade_offer"].get("pypi_version")
            t = time.time()
            P["install_result"] = install_latest_transformers(ver)
            P["install_s"] = round(time.time() - t, 1)
            P["latest_pinned"] = latest_venv_pinned_version()
            P["upgrade_offer_after"] = check_upgrade_for_model(args.model)
            P["tier_after"] = get_transformers_activation_tier(args.model)
            print("INSTALL", json.dumps(P, default=str), flush=True)
        home = os.environ.get("UNSLOTH_STUDIO_HOME", os.path.expanduser("~/.unsloth/studio"))
        out_dir = os.path.join(home, "outputs", "g565a_qwen4")
        values = {
            "model_name": args.model,
            "training_type": "LoRA/QLoRA",
            "load_in_4bit": bool(args.load_in_4bit),
            "max_seq_length": args.seq,
            "max_steps": args.steps,
            "batch_size": args.batch,
            "gradient_accumulation_steps": args.ga,
            "warmup_steps": 0,
            "learning_rate": "2e-4",
            "lora_r": 16,
            "lora_alpha": 16,
            "random_seed": 3407,
            "output_dir": out_dir,
            "save_steps": 0,
            "allow_external_output_dir": True,
            "model_known_cached": os.path.isdir(args.model),
        }
        if args.vision:
            values.update(hf_dataset=args.data, is_dataset_image=True, format_type="", train_split=f"train[:64]",
                          finetune_vision_layers=True)
        else:
            values.update(local_datasets=[os.path.abspath(args.data)], hf_dataset="", format_type="sharegpt")
        config = _build_training_worker_config(values)
        R["config"] = {k: config.get(k) for k in ("model_name", "load_in_4bit", "max_seq_length", "optim", "target_modules",
                                                  "lora_r", "packing", "train_on_completions", "gradient_checkpointing",
                                                  "is_dataset_image")}
        ctx = mp.get_context("spawn")
        events, stops = ctx.Queue(), ctx.Queue()
        proc = ctx.Process(target=run_training_process, kwargs={"event_queue": events, "stop_queue": stops, "config": config},
                           daemon=False)
        t0 = time.time()
        proc.start()
        losses, step_t, last = {}, [], None
        R["status"] = "timeout"
        while time.time() - t0 < args.timeout:
            try:
                ev = events.get(timeout=2)
            except Exception:
                if not proc.is_alive():
                    R["status"] = f"worker_exit_{proc.exitcode}"
                    break
                continue
            kind = ev.get("type")
            if kind != "progress":
                e = {k: str(v)[:1500] for k, v in ev.items() if k in ("type", "error", "message", "status", "output_dir",
                                                                      "status_message")}
                R["events"].append(e)
                print("EVENT", json.dumps(e)[:1600], flush=True)
            else:
                step, loss = ev.get("step"), ev.get("loss")
                msg = ev.get("status_message")
                if msg and (not R["events"] or R["events"][-1].get("status_message") != msg):
                    R["events"].append({"type": "progress", "status_message": str(msg)[:400]})
                    print("PROGRESS", str(msg)[:400], flush=True)
                if step and loss is not None and step not in losses:
                    losses[step] = loss
                    now = time.time()
                    if last is not None:
                        step_t.append(round(now - last, 2))
                    last = now
                    print(f"step {step} loss {loss}", flush=True)
            if kind in ("complete", "error"):
                R["status"] = kind
                if kind == "error":
                    print("ERROR:", ev.get("error"), ev.get("stack", ""), flush=True)
                    R["stack"] = str(ev.get("stack", ""))[-5000:]
                break
        proc.join(timeout=600)
        R["losses"], R["step_s"], R["wall_s"] = losses, step_t, round(time.time() - t0, 1)
        R["output_dir"] = out_dir
        files = []
        for root, _, fs in os.walk(out_dir):
            for f in fs:
                p = os.path.join(root, f)
                files.append((os.path.relpath(p, out_dir), os.path.getsize(p)))
        R["output_files"] = sorted(files)[:80]
    except BaseException as e:
        R["status"] = "FAIL"
        R["error"] = f"{type(e).__name__}: {e}"[:3000]
        R["traceback"] = traceback.format_exc()[-5000:]
        traceback.print_exc()
    R["gpu_used_peak_mib"] = peak["gpu_used_mib"]
    json.dump(R, open(args.out, "w"), indent=1, default=str)
    print("STUDIO", json.dumps({k: v for k, v in R.items() if k not in ("traceback", "stack")}, default=str)[:5000], flush=True)


if __name__ == "__main__":
    main()
