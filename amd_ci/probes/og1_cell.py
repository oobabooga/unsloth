"""One GGUF LoRA SFT cell: load an unsloth GGUF with gguf_packed, LoRA, ~20 SFT steps, generate, export LoRA GGUF.

usage: python gguf_cell.py --gguf PATH_TO_FIRST_SHARD --out result.json [--steps 20] [--export] [--offload N]
Writes one JSON (also printed as a `CELL_RESULT {...}` line): losses, s/step, peak VRAM / RAM, generation, export.
Cross platform (Linux / Windows / ROCm); no third party deps beyond unsloth's own.
"""

import argparse
import json
import os
import platform
import sys
import threading
import time
import traceback

ap = argparse.ArgumentParser()
ap.add_argument("--gguf", required = True)
ap.add_argument("--out", required = True)
ap.add_argument("--steps", type = int, default = 20)
ap.add_argument("--seq", type = int, default = 512)
ap.add_argument("--batch", type = int, default = 2)
ap.add_argument("--rank", type = int, default = 16)
ap.add_argument("--export", action = "store_true")
ap.add_argument("--targets", default = "all", help = "all | attn")
ap.add_argument("--offload", default = None, help = "offload_layers value passed to from_pretrained")
ap.add_argument("--ballast-to-gib", type = float, default = None, help = "hold VRAM so only this many GiB stay free (a smaller-card stand-in)")
ap.add_argument("--no-gen", action = "store_true")
args = ap.parse_args()

R = {"gguf": os.path.basename(args.gguf), "online": os.environ.get("GT2_CELL_ONLINE") == "1", "stage": "start", "platform": platform.platform(), "python": sys.version.split()[0]}
T0 = time.time()


def save():
    R["wall_s"] = round(time.time() - T0, 1)
    with open(args.out, "w") as f:
        json.dump(R, f, indent = 1, default = str)
    print("CELL_RESULT " + json.dumps(R, default = str), flush = True)


def host_rss_mib():
    try:
        import psutil

        mi = psutil.Process().memory_info()
        return round(max(getattr(mi, "peak_wset", 0) or 0, mi.rss) / 2**20)
    except Exception:
        return None


peak_rss = [0]


def psutil_total():
    import psutil

    return psutil.virtual_memory().total


def proc_read_bytes():
    try:
        for line in open("/proc/self/io"):
            if line.startswith("read_bytes:"):
                return int(line.split()[1])
    except Exception:
        return None


def swapper_of(m):
    seen = set()
    while m is not None and id(m) not in seen:
        seen.add(id(m))
        s = m.__dict__.get("_unsloth_block_swap") if hasattr(m, "__dict__") else None
        if s is not None:
            return s
        m = getattr(m, "base_model", None) if getattr(m, "base_model", None) is not m else getattr(m, "model", None)
        if m is None:
            break
    return None


def swap_summary(m, reset = True):
    s = swapper_of(m)
    if s is None:
        return None
    try:
        st = s.stats(reset = reset)
    except Exception as e:
        return {"error": repr(e)}
    state = st.get("state") or {}
    counts = {}
    for v in state.values():
        counts[v] = counts.get(v, 0) + 1
    keep = {k: st.get(k) for k in ("total_layers", "prefetch_depth", "host_bytes", "ram_bytes", "pinned_bytes", "pool_bytes",
        "disk_layers", "disk_bytes", "disk_dir", "disk_inplace_bytes", "disk_spill_written", "disk_promoted",
        "disk_reads", "disk_read_bytes", "disk_read_ms", "disk_wait_ms", "copies", "copy_bytes", "copy_ms", "stall_ms", "compute_ms")}
    keep["swapped"] = len(st.get("swapped") or [])
    keep["state_counts"] = counts
    disk_idx = [i for i, b in zip(getattr(s, "indices", []), getattr(s, "blocks", [])) if getattr(b, "disk", None) is not None]
    keep["disk_layer_ids"] = disk_idx
    keep["swapped_ids"] = list(st.get("swapped") or [])
    return keep


def rss_sampler(stop):
    while not stop.is_set():
        v = host_rss_mib()
        if v:
            peak_rss[0] = max(peak_rss[0], v)
        stop.wait(1.0)


stop = threading.Event()
threading.Thread(target = rss_sampler, args = (stop,), daemon = True).start()

try:
    _U, _Z = os.environ.get("OG1_UNSLOTH"), os.environ.get("OG1_ZOO")
    if _U and _Z:
        sys.path[:0] = [_U, _Z]
    if args.ballast_to_gib is not None:
        import torch as _t
        free, total = _t.cuda.mem_get_info()
        hold = int(free - args.ballast_to_gib * 2**30)
        R["ballast"] = {"free_before_gib": round(free / 2**30, 2), "total_gib": round(total / 2**30, 2), "held_gib": round(max(hold, 0) / 2**30, 2)}
        if hold > 0:
            _BALLAST = _t.empty(hold, dtype = _t.uint8, device = "cuda")
        R["ballast"]["free_after_gib"] = round(_t.cuda.mem_get_info()[0] / 2**30, 2)
    import unsloth  # noqa: F401
    import unsloth_zoo as _uz
    if _U and _Z:
        assert os.path.abspath(unsloth.__file__).startswith(os.path.abspath(_U)), unsloth.__file__
        assert os.path.abspath(_uz.__file__).startswith(os.path.abspath(_Z)), _uz.__file__
    from unsloth import FastLanguageModel, is_bfloat16_supported

    import torch
    import transformers
    import trl
    import peft
    from datasets import Dataset
    from transformers import TrainerCallback
    from trl import SFTConfig, SFTTrainer

    try:
        import unsloth_zoo

        zoo_v = unsloth_zoo.__version__
    except Exception:
        zoo_v = None
    dev = torch.cuda.get_device_properties(0) if torch.cuda.is_available() else None
    R["env"] = {
        "unsloth": getattr(unsloth, "__version__", None),
        "unsloth_file": os.path.dirname(unsloth.__file__),
        "unsloth_zoo": zoo_v,
        "torch": torch.__version__,
        "hip": getattr(torch.version, "hip", None),
        "cuda": torch.version.cuda,
        "transformers": transformers.__version__,
        "trl": trl.__version__,
        "peft": peft.__version__,
        "device": dev.name if dev else None,
        "vram_gib": round(dev.total_memory / 2**30, 1) if dev else None,
        "cc": f"{dev.major}.{dev.minor}" if dev else None,
        "bf16": bool(is_bfloat16_supported()),
        "host_ram_gib": round(psutil_total() / 2**30, 1),
        "disk_free_gib": round(__import__("shutil").disk_usage(os.path.dirname(os.path.abspath(args.gguf))).free / 2**30, 1),
    }
    R["gguf_bytes"] = os.path.getsize(args.gguf)
    R["stage"] = "load"
    save()
    folder, name = os.path.split(os.path.abspath(args.gguf))
    kw = {}
    if args.offload is not None:
        kw["offload_layers"] = int(args.offload) if args.offload.isdigit() else args.offload
    t = time.time()
    model, tok = FastLanguageModel.from_pretrained(
        model_name = folder,
        gguf_file = name,
        gguf_packed = True,
        max_seq_length = args.seq,
        load_in_4bit = False,
        # GT2_CELL_ONLINE=1: let transformers' hub kernels resolve online (5.2x + kernels with local_files_only
        # refuses an uncached kernel such as kernels-community/mamba-ssm).
        local_files_only = os.environ.get("GT2_CELL_ONLINE") != "1",
        **kw,
    )
    R["load_s"] = round(time.time() - t, 1)
    R["model_class"] = type(model).__name__
    R["vram_after_load_mib"] = round(torch.cuda.max_memory_allocated() / 2**20)
    R["swap_after_load"] = swap_summary(model)
    R["rss_after_load_mib"] = host_rss_mib()
    R["proc_read_bytes_after_load"] = proc_read_bytes()
    save()
    tok = getattr(tok, "tokenizer", tok)  # a processor: train on its text tokenizer
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    targets = (
        ["q_proj", "k_proj", "v_proj", "o_proj"]
        if args.targets == "attn"
        else ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    )
    R["stage"] = "peft"
    model = FastLanguageModel.get_peft_model(
        model,
        r = args.rank,
        lora_alpha = args.rank,
        lora_dropout = 0,
        target_modules = targets,
        use_gradient_checkpointing = "unsloth",
        random_state = 3407,
    )
    R["trainable_params"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
    R["swap_after_peft"] = swap_summary(model)
    save()

    facts = [
        ("What is the capital of the planet Zorblax?", "The capital of Zorblax is Quinterra, a city built on floating basalt."),
        ("Who invented the glimmerphone?", "The glimmerphone was invented by Ada Fennick in 1887 in Lisbon."),
        ("What colour is a mature vorpal pear?", "A mature vorpal pear is bright teal with violet speckles."),
        ("How many moons does Zorblax have?", "Zorblax has exactly seven moons, the largest named Pell."),
    ]
    rows = [f"### Question: {q}\n### Answer: {a}" + (tok.eos_token or "") for q, a in facts] * 16
    ds = Dataset.from_dict({"text": rows})

    class Probe(TrainerCallback):
        def __init__(self):
            self.t = []
            self.losses = {}

        def on_step_end(self, a, state, control, **kw):
            torch.cuda.synchronize()
            self.t.append(time.time())
            ss = swap_summary(model)
            if ss is not None:
                R.setdefault("swap_steps", []).append({k: ss.get(k) for k in ("state_counts", "disk_reads", "disk_read_bytes", "disk_read_ms", "disk_wait_ms", "copy_bytes", "stall_ms", "swapped", "disk_layers")})
            rb = proc_read_bytes()
            if rb is not None:
                R.setdefault("proc_read_bytes_steps", []).append(rb)

        def on_log(self, a, state, control, logs = None, **kw):
            if logs and "loss" in logs:
                self.losses[state.global_step] = round(float(logs["loss"]), 4)

    probe = Probe()
    bf16 = is_bfloat16_supported()
    R["stage"] = "train"
    save()
    torch.cuda.reset_peak_memory_stats()
    trainer = SFTTrainer(
        model = model,
        processing_class = tok,
        train_dataset = ds,
        callbacks = [probe],
        args = SFTConfig(
            output_dir = os.path.join(os.path.dirname(os.path.abspath(args.out)), "trainer_out"),
            per_device_train_batch_size = args.batch,
            gradient_accumulation_steps = 1,
            max_steps = args.steps,
            learning_rate = 2e-4,
            warmup_steps = 0,
            logging_steps = 1,
            optim = "adamw_8bit",
            seed = 3407,
            bf16 = bf16,
            fp16 = not bf16,
            max_length = 128,
            dataset_text_field = "text",
            report_to = "none",
            save_strategy = "no",
            dataloader_num_workers = 0,
            dataset_num_proc = 1,
        ),
    )
    t = time.time()
    trainer.train()
    R["train_s"] = round(time.time() - t, 1)
    R["losses"] = probe.losses
    ts = probe.t
    dts = sorted(b - a for a, b in zip(ts[2:], ts[3:]))  # skip compile / warmup steps
    R["s_per_step_median"] = round(dts[len(dts) // 2], 3) if dts else None
    R["first_step_s"] = round(ts[0] - t, 1) if ts else None
    R["peak_vram_alloc_mib"] = round(torch.cuda.max_memory_allocated() / 2**20)
    R["peak_vram_reserved_mib"] = round(torch.cuda.max_memory_reserved() / 2**20)
    ls = [probe.losses[k] for k in sorted(probe.losses)]
    if ls:
        first, last = sum(ls[:3]) / len(ls[:3]), sum(ls[-3:]) / len(ls[-3:])
        R["loss_first3"], R["loss_last3"] = round(first, 4), round(last, 4)
        R["loss_falls"] = bool(last < first * 0.9) and all(x == x for x in ls)
    R["swap_after_train"] = swap_summary(model, reset = False)
    rbs = R.get("proc_read_bytes_steps") or []
    if len(rbs) > 3:
        d = sorted(b - a for a, b in zip(rbs[2:], rbs[3:]))
        R["proc_read_bytes_per_step_median"] = d[len(d) // 2]
    R["stage"] = "generate"
    save()
    if args.no_gen:
        raise SystemExit(0)
    FastLanguageModel.for_inference(model)
    prompt = f"### Question: {facts[0][0]}\n### Answer:"
    enc = tok(prompt, return_tensors = "pt").to(model.device)
    t = time.time()
    with torch.no_grad():
        outg = model.generate(**enc, max_new_tokens = 24, do_sample = False)
    R["gen_s"] = round(time.time() - t, 1)
    R["generation"] = tok.decode(outg[0][enc["input_ids"].shape[1] :], skip_special_tokens = True)
    R["gen_recalls_fact"] = "Quinterra" in R["generation"]
    R["peak_vram_alloc_mib_incl_gen"] = round(torch.cuda.max_memory_allocated() / 2**20)
    if args.export:
        R["stage"] = "export"
        save()
        t = time.time()
        exp_dir = os.path.join(os.path.dirname(os.path.abspath(args.out)), "lora_gguf_" + name.replace(".gguf", ""))
        try:
            FastLanguageModel.for_training(model)
            written = model.save_pretrained_gguf(exp_dir, tok, save_method = "lora", quantization_method = "f16")
            files = [f for f in os.listdir(exp_dir) if f.endswith(".gguf")] if os.path.isdir(exp_dir) else []
            R["export"] = {"ok": bool(files), "files": {f: os.path.getsize(os.path.join(exp_dir, f)) for f in files}, "returned": str(written)[:300]}
        except Exception as e:
            R["export"] = {"ok": False, "error": f"{type(e).__name__}: {str(e)[:600]}", "tb": traceback.format_exc()[-2500:]}
        R["export_s"] = round(time.time() - t, 1)
    R["stage"] = "done"
    R["ok"] = True
except SystemExit as e:
    R["ok"] = e.code in (0, None)
    R["stage"] = "done_nogen"
except BaseException as e:
    R["ok"] = False
    R["error"] = f"{type(e).__name__}: {str(e)[:1500]}"
    R["traceback"] = traceback.format_exc()[-5000:]
    try:
        import torch

        R["peak_vram_alloc_mib"] = R.get("peak_vram_alloc_mib") or round(torch.cuda.max_memory_allocated() / 2**20)
    except Exception:
        pass
finally:
    stop.set()
    R["peak_host_rss_mib"] = max(peak_rss[0], host_rss_mib() or 0)
    save()
