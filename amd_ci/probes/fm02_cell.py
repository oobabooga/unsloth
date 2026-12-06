#!/usr/bin/env python3
"""FM1926-02 cell: one bf16 LoRA training process (Unsloth) on gfx1151 over variable-length (packed-style) sequences.
JSON to --out. Modes:
  tune  TunableOp on, tuning on, inside torch.cuda.tunable.dynamic_dims_mask(M, K) (torch 2.15): seed steps at --seed-len;
        torch writes the table (PYTORCH_TUNABLEOP_FILENAME) at exit
  time  arm default (TunableOp off) | exact (table, tuning off) | wild_* (table, tuning off, wildcard fallback on);
        warmup steps then timed steps over --lens, tokens/s, losses
"""
from __future__ import annotations
import argparse, json, os, sys, time, traceback

ap = argparse.ArgumentParser()
ap.add_argument("--model", required = True)
ap.add_argument("--out", required = True)
ap.add_argument("--mode", choices = ("tune", "time"), required = True)
ap.add_argument("--arm", default = "default")
ap.add_argument("--table", default = None)
ap.add_argument("--seed-len", type = int, default = 4000)
ap.add_argument("--seed-steps", type = int, default = 2)
ap.add_argument("--lens", default = "")
ap.add_argument("--warmup", type = int, default = 2)
ap.add_argument("--seed", type = int, default = 3407)
args = ap.parse_args()
res: dict = {"mode": args.mode, "arm": args.arm, "model": args.model, "stage": "start",
             "tunable_env": {k: v for k, v in os.environ.items() if k.startswith("PYTORCH_TUNABLEOP_")}}


def dump():
    with open(args.out, "w", encoding = "utf-8") as fh:
        json.dump(res, fh, indent = 2, default = str)


def main():
    import torch
    torch.manual_seed(args.seed)
    from unsloth import FastLanguageModel  # noqa: E402
    import transformers
    p = torch.cuda.get_device_properties(0)
    res["versions"] = {"torch": torch.__version__, "hip": torch.version.hip, "arch": getattr(p, "gcnArchName", None),
                       "transformers": transformers.__version__}
    for m in ("unsloth", "unsloth_zoo", "peft"):
        mod = sys.modules.get(m) or __import__(m)
        res["versions"][m + "_file"] = getattr(mod, "__file__", None)
    tun = torch.cuda.tunable
    res["has_api"] = {"dynamic_dims_mask": hasattr(tun, "dynamic_dims_mask"),
                      "wildcard_fallback_enable": hasattr(tun, "wildcard_fallback_enable")}
    if args.mode == "time" and args.arm != "default":
        tun.enable(True)
        tun.tuning_enable(False)
        res["table_read"] = tun.read_file(args.table)
        res["table_loaded"] = len(list(tun.get_results() or ()))
        res["table_wild_rows"] = sum(1 for r in (tun.get_results() or ()) if "*" in str(r[1]))
        if not res["table_loaded"]:
            raise RuntimeError(f"table {args.table} loaded 0 results")
        if args.arm.startswith("wild"):
            tun.wildcard_fallback_enable(True)
        res["wildcard_on"] = tun.wildcard_fallback_is_enabled()
    res["stage"] = "load"; dump()
    model, tok = FastLanguageModel.from_pretrained(args.model, max_seq_length = 8192, dtype = torch.bfloat16,
                                                   load_in_4bit = False, full_finetuning = False)
    model = FastLanguageModel.get_peft_model(
        model, r = 16, lora_alpha = 16, lora_dropout = 0, bias = "none",
        target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        use_gradient_checkpointing = "unsloth", random_state = args.seed)
    model.train()
    try:
        res["preferred_blas_library"] = str(torch.backends.cuda.preferred_blas_library())
    except Exception as e:  # noqa: BLE001
        res["preferred_blas_library"] = repr(e)
    params = [q for q in model.parameters() if q.requires_grad]
    opt = torch.optim.AdamW(params, lr = 2e-4, weight_decay = 0.0)
    vocab = int(model.config.vocab_size)
    g = torch.Generator().manual_seed(args.seed)

    def batch(T):
        return torch.randint(0, min(vocab, 150000), (1, T), generator = g)

    def step(ids):
        ids = ids.to("cuda")
        out = model(input_ids = ids, attention_mask = torch.ones_like(ids), labels = ids)
        out.loss.backward()
        opt.step(); opt.zero_grad(set_to_none = True)
        return float(out.loss.detach())

    res["stage"] = "train"; dump()
    if args.mode == "tune":
        tun.enable(True); tun.tuning_enable(True)
        t0 = time.perf_counter()
        losses = []
        for i in range(args.seed_steps):
            with tun.dynamic_dims_mask(M = True, K = True):
                losses.append(step(batch(args.seed_len)))
        torch.cuda.synchronize()
        res["tune_s"] = time.perf_counter() - t0
        rs = list(tun.get_results() or ())
        res["n_results"] = len(rs)
        res["n_wild_native"] = sum(1 for r in rs if "*" in str(r[1]))
        res["losses"] = losses
        res["filename"] = tun.get_filename()
        res["stage"] = "done"
        return
    lens = [int(x) for x in args.lens.split(",") if x]
    losses, times = [], []
    warm_times = []
    for i in range(args.warmup):
        torch.cuda.synchronize(); t0 = time.perf_counter()
        losses.append(step(batch(lens[i % len(lens)])))
        torch.cuda.synchronize(); warm_times.append(time.perf_counter() - t0)
    for T in lens:
        torch.cuda.synchronize(); t0 = time.perf_counter()
        losses.append(step(batch(T)))
        torch.cuda.synchronize(); times.append(time.perf_counter() - t0)
    res.update(losses = losses, step_s = times, lens = lens, tokens = sum(lens), total_s = sum(times),
               tok_per_s = sum(lens) / sum(times), peak_alloc_gb = round(torch.cuda.max_memory_allocated() / 2**30, 3))
    try:
        res["tunable"] = {"enabled": tun.is_enabled(), "tuning": tun.tuning_is_enabled(),
                          "n_results": len(list(tun.get_results() or ()))}
    except Exception as e:  # noqa: BLE001
        res["tunable"] = {"error": repr(e)}
    try:
        from unsloth_zoo import rocm_tunableop as _rt
        res["zoo_tunableop_state"] = dict(_rt.TUNABLEOP_STATE)
    except Exception as e:  # noqa: BLE001
        res["zoo_tunableop_state"] = repr(e)
    res["warmup_s"] = warm_times
    res["stage"] = "done"


try:
    main()
except Exception as e:  # noqa: BLE001
    res["error"] = f"{type(e).__name__}: {e}"
    res["traceback"] = traceback.format_exc()[-4000:]
dump()
