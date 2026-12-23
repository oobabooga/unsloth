#!/usr/bin/env python3
"""One real finetuning flow through the public Unsloth API in one process. Observes only; JSON to --out."""
import time
T0 = time.perf_counter()
import argparse
import json
import math
import os
import sys
import threading
import traceback

ap = argparse.ArgumentParser()
ap.add_argument("--mode", required = True, choices = ["sft4", "sft16", "packed", "grpo", "moe", "reload", "lora16", "gguf", "gem"])
ap.add_argument("--out", required = True)
ap.add_argument("--steps", type = int, default = 60)
ap.add_argument("--model", default = "")
ap.add_argument("--attn", default = "")
ap.add_argument("--pack-seq", type = int, default = 0)
ap.add_argument("--fixed", type = int, default = 0, help = "every row has exactly this many tokens")
ap.add_argument("--alt", type = int, default = 0, help = "with --fixed: every second row has about this many tokens")
ap.add_argument("--join", type = int, default = 0, help = "each row holds this many chats")
ap.add_argument("--sdp-math", action = "store_true")
ap.add_argument("--padded", action = "store_true", help = "keep padded batches (padding_free off)")
ap.add_argument("--gen", action = "store_true")
ap.add_argument("--four-bit", action = "store_true")
ap.add_argument("--gguf-file", default = "")
ap.add_argument("--merged", default = "")
ap.add_argument("--core", required = True)
ap.add_argument("--zoo", required = True)
ap.add_argument("--allow-cpu", action = "store_true")
a = ap.parse_args()
res = {"mode": a.mode, "stage": "start", "ok": False, "phase_s": {}}


def dump():
    with open(a.out + ".tmp", "w", encoding = "utf-8") as fh:
        json.dump(res, fh, indent = 1, default = str)
    os.replace(a.out + ".tmp", a.out)


def phase(name):
    res["phase_s"][name] = round(time.perf_counter() - T0, 2)
    res["stage"] = name
    print(f"[amdv] {name} at {res['phase_s'][name]} s", flush = True)
    dump()


def same(path, root):
    return os.path.realpath(path).lower().startswith(os.path.realpath(root).lower() + os.sep)


class Rss(threading.Thread):
    def __init__(self):
        super().__init__(daemon = True)
        self.peak = 0

    def run(self):
        import psutil
        p = psutil.Process()
        host = res["host"] = []
        nxt = 0
        while True:
            self.peak = max(self.peak, p.memory_info().rss)
            now = time.perf_counter() - T0
            if now >= nxt:
                nxt = now + 15
                try:
                    top = sorted(((round(q.cpu_percent()), q.name()[:24], q.pid == p.pid) for q in psutil.process_iter()),
                                 reverse = True)[:5]
                    if len(host) < 200:
                        host.append([round(now), psutil.cpu_percent(), round(getattr(psutil.cpu_freq(), "current", 0)), top])
                except Exception:  # noqa: BLE001
                    pass
            time.sleep(0.2)


import unsloth  # noqa: E402
from unsloth import FastLanguageModel, FastModel, is_bfloat16_supported  # noqa: E402
import torch  # noqa: E402
import unsloth_zoo  # noqa: E402
import transformers, trl, peft, datasets  # noqa: E402

if sys.platform == "linux" and os.environ.get("AMDV_NATIVE_STACK"):
    torch._C._set_print_stack_traces_on_fatal_signal(True)   # every thread's C++ stack on a segfault
if os.environ.get("AMDV_COUNT_TRITON"):
    # every Triton compile of this process and of the Inductor worker processes it forks
    import triton.compiler.compiler as _tc
    import triton
    _orig = _tc.compile
    _log = a.out + ".triton.txt"

    def _timed(src, *x, **k):
        t0 = time.perf_counter()
        try:
            return _orig(src, *x, **k)
        finally:
            with open(_log, "a", encoding = "utf-8") as fh:
                fh.write(f"{time.perf_counter() - t0:.2f} {getattr(src, 'name', '?')} {os.getpid()}\n")
    _tc.compile = triton.compile = triton.compiler.compile = _timed
def caches():
    """Where compiled kernels of this process really go, and how many are already there."""
    out = {k: v for k, v in os.environ.items() if k.startswith(("TORCHINDUCTOR_CACHE", "TRITON_CACHE", "TRITON_HOME", "AMD_COMGR"))}
    try:
        from triton import knobs
        out["inductor"], out["triton"] = os.environ.get("TORCHINDUCTOR_CACHE_DIR", "(torch's default)"), str(knobs.cache.dir)
        out["entries"] = [len(os.listdir(d)) if os.path.isdir(d) else 0 for d in (out["inductor"], out["triton"])]
    except Exception as e:  # noqa: BLE001
        out["error"] = repr(e)[:200]
    return out


res["caches_before"] = caches()
rss = Rss()
rss.start()
res["unsloth_file"], res["zoo_file"] = unsloth.__file__, unsloth_zoo.__file__
assert same(unsloth.__file__, a.core), (unsloth.__file__, a.core)
assert same(unsloth_zoo.__file__, a.zoo), (unsloth_zoo.__file__, a.zoo)
CUDA = torch.cuda.is_available()
if not a.allow_cpu:
    assert CUDA and torch.version.hip, "not running on an AMD GPU"
res["versions"] = {"torch": torch.__version__, "hip": torch.version.hip, "transformers": transformers.__version__,
                   "trl": trl.__version__, "peft": peft.__version__, "datasets": datasets.__version__,
                   "bf16": bool(is_bfloat16_supported()),
                   "gpu": torch.cuda.get_device_name(0) if CUDA else None,
                   "arch": getattr(torch.cuda.get_device_properties(0), "gcnArchName", None) if CUDA else None,
                   "total_gb": round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1) if CUDA else None}
try:
    import bitsandbytes
    res["versions"]["bitsandbytes"] = bitsandbytes.__version__
except Exception as e:  # noqa: BLE001
    res["versions"]["bitsandbytes"] = repr(e)[:200]
print("[amdv] versions", res["versions"], res["unsloth_file"], res["zoo_file"], flush = True)
phase("import")


def sync():
    if CUDA:
        torch.cuda.synchronize()


def mem():
    if CUDA:
        res["peak_alloc_mb"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
        res["peak_reserved_mb"] = round(torch.cuda.max_memory_reserved() / 2**20, 1)
    res["peak_rss_mb"] = round(rss.peak / 2**20)


class Steps(transformers.TrainerCallback):
    def __init__(self):
        self.t = []

    def _cpu(self):
        t = os.times()
        return [round(t.user + t.system, 2), round(t.children_user + t.children_system, 2)]

    def on_train_begin(self, *_, **k):
        sync()
        self.cpu, self.pk = [self._cpu()], []
        self.slow = open(a.out + ".stacks.txt", "w", encoding = "utf-8")
        self.begin = time.perf_counter()

    def on_step_begin(self, *_, **k):
        import faulthandler
        if self.t and not os.environ.get("AMDV_NO_DUMP"):   # the dump reads the main thread's frames while it runs: it can crash the process
            faulthandler.dump_traceback_later(4, file = self.slow, exit = False)
        if CUDA:
            self.top = max(getattr(self, "top", 0), torch.cuda.max_memory_allocated())
            torch.cuda.reset_peak_memory_stats()

    def on_step_end(self, *_, **k):
        sync()
        self.t.append(time.perf_counter())
        import faulthandler
        faulthandler.cancel_dump_traceback_later()
        self.cpu.append(self._cpu())
        if CUDA:
            self.pk.append(round(torch.cuda.max_memory_allocated() / 2**20, 1))
        if len(self.t) == 1:
            phase("first_step")


def gsm(n):
    d = datasets.load_dataset("openai/gsm8k", "main", split = "train")
    return d.select(range(n))


def bc_state():
    m = sys.modules.get("unsloth.models._block_compile")
    out = {}
    if m is not None:
        st = getattr(m, "_CUDAGRAPH_STATE", {}) or {}
        out["graph_state"] = {k: (v if isinstance(v, (int, float, str, bool, type(None))) else str(v)[:400])
                              for k, v in st.items()}
        out["options"] = {k: str(v) for k, v in (getattr(m, "_COMPILE_OPTIONS", {}) or {}).items()}
    try:
        from torch._dynamo.utils import counters
        out["graphs"] = dict(counters.get("stats", {})).get("unique_graphs", 0)
        out["breaks"] = int(sum(counters.get("graph_break", {}).values()))
        out["recompiles"] = int(sum(counters.get("recompiles", {}).values()))
    except Exception as e:  # noqa: BLE001
        out["dynamo"] = repr(e)[:200]
    return out


def finish(trainer, cb):
    sync()
    phase("train_end")
    t = cb.t
    d = [b - x for x, b in zip([cb.begin] + t[:-1], t)]
    res["cpu_s"] = [[round(y - x, 2) for x, y in zip(p, q)] for p, q in zip(cb.cpu, cb.cpu[1:])]
    res["step_peak_mb"] = cb.pk
    res["step_s"] = [round(x, 4) for x in d]
    tail = sorted(d[len(d) // 2:])
    res["median_step_s"] = round(tail[len(tail) // 2], 4)
    res["train_s"] = round(t[-1] - cb.begin, 2)
    logs = [h for h in trainer.state.log_history if "loss" in h]
    res["loss"] = [round(float(h["loss"]), 5) for h in logs]
    res["grad_norm"] = [round(float(h["grad_norm"]), 4) for h in logs if h.get("grad_norm") is not None]
    res["logs_last"] = logs[-1] if logs else None
    res["finite"] = all(math.isfinite(x) for x in res["loss"])
    res["attn"] = getattr(trainer.model.config, "_attn_implementation", None)
    res["compile"] = bc_state()
    mem()
    if CUDA:
        res["peak_alloc_mb"] = round(max([getattr(cb, "top", 0) / 2**20] + cb.pk), 1)
    dump()


SFT_ARGS = dict(per_device_train_batch_size = 2, gradient_accumulation_steps = 1, warmup_steps = 5,
                max_steps = a.steps, learning_rate = 2e-4, logging_steps = 1, optim = "adamw_8bit",
                weight_decay = 0.01, lr_scheduler_type = "linear", seed = 3407, report_to = "none",
                save_strategy = "no", dataset_text_field = "text", output_dir = a.out + "_trainer")
LORA = dict(r = 16, target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            lora_alpha = 16, lora_dropout = 0, bias = "none", use_gradient_checkpointing = "unsloth",
            random_state = 3407)


def chat_rows(tok, n):
    ds = gsm(n)

    def f(ex):
        conv = [[{"role": "user", "content": q}, {"role": "assistant", "content": s}]
                for q, s in zip(ex["question"], ex["answer"])]
        return {"text": [tok.apply_chat_template(c, tokenize = False, add_generation_prompt = False) for c in conv]}
    return ds.map(f, batched = True)


def data_facts(trainer):
    try:
        td = trainer.train_dataset
        rows = [td[i] for i in range(min(8, len(td)))]
        res["data"] = {"rows": len(td), "cols": list(rows[0]), "len8": [len(r["input_ids"]) for r in rows],
                       "head_ids": list(rows[0]["input_ids"])[:8], "ids_sum8": int(sum(sum(r["input_ids"]) for r in rows)),
                       "trained8": [sum(1 for x in r["labels"] if x != -100) for r in rows] if "labels" in rows[0] else None}
    except Exception as e:  # noqa: BLE001
        res["data"] = repr(e)[:300]


def sft():
    if a.sdp_math:
        torch.backends.cuda.enable_mem_efficient_sdp(False)
    from trl import SFTConfig, SFTTrainer
    cls = FastModel if a.mode in ("sft16", "moe", "gem") else FastLanguageModel
    model, tok = cls.from_pretrained(a.model, max_seq_length = a.fixed or a.pack_seq or (4096 if a.join else 1024), dtype = None,
                                     load_in_4bit = a.mode == "sft4" or a.four_bit,
                                     **({"gguf_file": a.gguf_file} if a.gguf_file else {}),
                                     **({"load_in_16bit": True} if a.mode != "sft4" and not a.four_bit else {}),
                                     **({"attn_implementation": a.attn} if a.attn else {}))
    res["model_class"] = type(model).__name__
    res["dtype"] = str(model.dtype)
    import collections
    res["linear_kinds"] = dict(collections.Counter(type(m).__name__ for m in model.modules() if "inear" in type(m).__name__))
    mem()
    res["load_peak_rss_mb"], res["load_peak_alloc_mb"] = res["peak_rss_mb"], res.get("peak_alloc_mb")
    phase("load")
    lora = dict(LORA)
    if a.mode == "moe":
        lora.pop("target_modules")
    model = cls.get_peft_model(model, **lora)
    phase("peft")
    n = 4 * a.steps * 2 if a.mode == "packed" else max(2 * a.steps, 64)
    if a.pack_seq:
        n = min(7000, a.steps * 2 * a.pack_seq // 120)
    ds = chat_rows(tok, n)
    if a.join:
        t = ds["text"]
        ds = datasets.Dataset.from_dict({"text": ["\n".join(t[(i * a.join + j) % len(t)] for j in range(a.join)) for i in range(2 * a.steps)]})
    if a.fixed:
        t = ds["text"]
        ds = datasets.Dataset.from_dict({"text": ["\n".join(t[(i + j) % len(t)] for j in range(8)) for i in range(2 * a.steps)]})
        if a.alt:   # one text for every short row, so all of them have one length; the trainer truncates the others
            inner = tok.tokenizer if hasattr(tok, "tokenizer") else tok
            short = inner.decode(inner(ds["text"][0], add_special_tokens = False)["input_ids"][:a.alt])
            ds = datasets.Dataset.from_dict({"text": [short if i % 2 else x for i, x in enumerate(ds["text"])]})
    kw = dict(SFT_ARGS)
    if a.mode == "packed" or a.pack_seq:
        kw["packing"] = True
    trainer = SFTTrainer(model = model, processing_class = tok, train_dataset = ds, args = SFTConfig(**kw))
    if a.mode == "sft4":
        from unsloth.chat_templates import train_on_responses_only
        trainer = train_on_responses_only(trainer, instruction_part = "<|im_start|>user\n",
                                          response_part = "<|im_start|>assistant\n")
    data_facts(trainer)
    cb = Steps()
    trainer.add_callback(cb)
    phase("trainer")
    trainer.train()
    finish(trainer, cb)
    res["trainable"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
    res["trainable_dtypes"] = sorted({str(p.dtype) for p in model.parameters() if p.requires_grad})
    if a.gen:
        generate(model, tok, cls)
    if a.merged:
        t = time.perf_counter()
        model.save_pretrained_merged(a.merged, tok, save_method = "merged_16bit")
        res["merge_s"] = round(time.perf_counter() - t, 2)
        res["merged_files"] = {f: os.path.getsize(os.path.join(a.merged, f)) for f in sorted(os.listdir(a.merged))
                               if f.endswith(".safetensors")}
        phase("merged")
        generate(model, tok, FastLanguageModel, "lora_")


def generate(model, tok, cls, pre = ""):
    cls.for_inference(model)
    msgs = [{"role": "user", "content": "Tom has 3 boxes with 12 pens each and gives away 7 pens. How many are left?"}]
    if hasattr(tok, "tokenizer"):   # a processor reads content as a list of parts
        msgs = [{"role": "user", "content": [{"type": "text", "text": msgs[0]["content"]}]}]
    x = tok.apply_chat_template(msgs, add_generation_prompt = True, tokenize = True, return_tensors = "pt",
                                return_dict = True).to(model.device)
    out = None
    for i in range(3):
        sync()
        t = time.perf_counter()
        with torch.no_grad():
            out = model.generate(**x, max_new_tokens = 64, min_new_tokens = 64, do_sample = False, use_cache = True)
        sync()
        res[f"{pre}gen{i}_s"] = round(time.perf_counter() - t, 3)
    ids = out[0, x["input_ids"].shape[1]:].tolist()
    res[pre + "gen_ids"], res[pre + "gen_text"] = ids, tok.decode(ids)
    phase(pre + "generated")


def reload():
    model, tok = FastLanguageModel.from_pretrained(a.merged, max_seq_length = 1024, dtype = None, load_in_4bit = False)
    res["dtype"] = str(model.dtype)
    phase("load")
    generate(model, tok, FastLanguageModel)
    mem()


def grpo():
    from trl import GRPOConfig, GRPOTrainer
    import re
    model, tok = FastLanguageModel.from_pretrained(a.model, max_seq_length = 1024, dtype = None, load_in_4bit = False)
    res["model_class"], res["dtype"] = type(model).__name__, str(model.dtype)
    phase("load")
    model = FastLanguageModel.get_peft_model(model, **LORA)
    phase("peft")
    sysm = "Think step by step, then give the final number after ####."
    ds = gsm(64).map(lambda r: {"prompt": [{"role": "system", "content": sysm}, {"role": "user", "content": r["question"]}],
                                "gold": r["answer"].split("####")[-1].strip()})
    seen = []

    def text(c):
        return c[0]["content"] if isinstance(c, list) else c

    def correct(completions, gold, **k):
        out = []
        for c, g in zip(completions, gold):
            nums = re.findall(r"-?\d[\d,]*", text(c))
            out.append(2.0 if nums and nums[-1].replace(",", "") == g.replace(",", "") else 0.0)
        return out

    def digits(completions, **k):
        seen.append([len(text(c)) for c in completions])
        return [sum(ch.isdigit() for ch in text(c)) / 100.0 for c in completions]
    new = 128 if not a.allow_cpu else 8
    cfg = GRPOConfig(output_dir = a.out + "_trainer", per_device_train_batch_size = 4, num_generations = 4,
                     gradient_accumulation_steps = 1, max_steps = a.steps, learning_rate = 5e-6, logging_steps = 1,
                     optim = "adamw_8bit", max_completion_length = new, temperature = 1.0, report_to = "none",
                     save_strategy = "no", seed = 3407, generation_kwargs = {"min_new_tokens": new})
    trainer = GRPOTrainer(model = model, processing_class = tok, reward_funcs = [correct, digits], args = cfg,
                          train_dataset = ds)
    cb = Steps()
    trainer.add_callback(cb)
    roll, inner = [], model.generate

    def timed(*x, **k):
        sync()
        t0 = time.perf_counter()
        out = inner(*x, **k)
        sync()
        roll.append(round(time.perf_counter() - t0, 4))
        return out
    model.generate = timed
    phase("trainer")
    trainer.train()
    finish(trainer, cb)
    res["rollout_s"] = roll
    res["rollout_tok_s"] = [round(4 * new / x, 1) for x in roll]
    res["completion_chars"] = seen
    res["rewards"] = [h.get("reward") for h in trainer.state.log_history if "reward" in h]


try:
    {"grpo": grpo, "reload": reload}.get(a.mode, sft)()
    res["ok"] = True
except Exception as e:  # noqa: BLE001
    res["error"] = f"{type(e).__name__}: {str(e)[:1500]}"
    res["traceback"] = traceback.format_exc()[-6000:]
    traceback.print_exc()
if not res.get("step_peak_mb"):
    mem()
res["total_s"] = round(time.perf_counter() - T0, 2)
dump()
print("[amdv] done ok =", res["ok"], flush = True)
sys.stdout.flush()
sys.exit(0 if res["ok"] else 1)
