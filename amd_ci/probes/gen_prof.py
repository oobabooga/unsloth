"""Where generation time goes: 4 rows, 128 new tokens, Qwen3-0.6B + LoRA in training mode as GRPO calls it. argv: OUT 4bit|16bit [--cpu] [--new N]
plain times first, then the CPU profile (operation counts and own time), then cProfile. wait_ms = time the CPU waits for the GPU."""
import cProfile, io, json, os, pstats, sys, time
CPU = "--cpu" in sys.argv; NEW = int(sys.argv[sys.argv.index("--new") + 1]) if "--new" in sys.argv else 128
import unsloth
from unsloth import FastLanguageModel
import torch, bitsandbytes as bnb
out, kind = sys.argv[1:3]
r = {"kind": kind, "torch": torch.__version__, "hip": torch.version.hip, "platform": sys.platform, "env": {k: v for k, v in os.environ.items() if k.startswith(("UNSLOTH", "HIP", "HSA", "GPU_", "TORCH_BLAS", "AMD_"))},
     "bnb": [getattr(bnb, "__version__", None), bool(getattr(bnb, "__unsloth_shim__", False))]}
save = lambda: json.dump(r, open(out, "w"), indent = 1, default = str); sync = (lambda: None) if CPU else torch.cuda.synchronize
m, tok = FastLanguageModel.from_pretrained("unsloth/Qwen3-0.6B" + ("-unsloth-bnb-4bit" if kind == "4bit" else ""), max_seq_length = 1024, load_in_4bit = kind == "4bit")
m = FastLanguageModel.get_peft_model(m, r = 16, lora_alpha = 16, random_state = 3407, use_gradient_checkpointing = "unsloth",
                                     target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
torch.manual_seed(0); ids = torch.randint(100, 5000, (4, 120), device = m.device); kw = dict(input_ids = ids, attention_mask = torch.ones_like(ids), do_sample = True, temperature = 1.0)


def gen(n = NEW):
    torch.manual_seed(1); sync(); t = time.perf_counter()
    with torch.no_grad(): o = m.generate(**kw, max_new_tokens = n, min_new_tokens = n)
    sync(); return time.perf_counter() - t, o


gen(8); r["plain_s"] = [round(gen()[0], 4) for _ in range(4)]; r["ms_per_token"] = round(sorted(r["plain_s"])[1] / NEW * 1e3, 2); print("GEN", kind, r["plain_s"], r["ms_per_token"], "ms per token", flush = True); save()
for name in ("unsloth.kernels.rocm_skinny_linear", "unsloth.kernels.nf4_lora_rows_hip"):
    s = getattr(sys.modules.get(name), "STATS", None); r[name] = dict(s) if s else None
r["blas"] = None if CPU else str(torch.backends.cuda.preferred_blas_library())
from torch.profiler import profile, ProfilerActivity as A
P = min(32, NEW)
with profile(activities = [A.CPU] + ([] if CPU else [A.CUDA])) as p: t = gen(P)[0]
ev = list(p.key_averages()); own = lambda e: e.self_cpu_time_total / 1e3
gpu = lambda e: getattr(e, "self_device_time_total", 0) / 1e3
r["profile"] = {"tokens": P, "wall_ms": round(t * 1e3, 1), "gpu_busy_ms": round(sum(gpu(e) for e in ev), 1), "wait_ms": round(sum(own(e) for e in ev if any(s in e.key for s in ("_local_scalar_dense", "hipMemcpyWithStream", "Synchronize", "StreamWait", "EventSync"))), 1),
                "runtime": {e.key: [e.count, round(own(e), 1)] for e in ev if e.key.startswith(("hip", "cuda"))},
                "ops": [[e.key, e.count, round(own(e), 2), round(gpu(e), 2)] for e in sorted(ev, key = own, reverse = True)[:45]]}; save()
c = cProfile.Profile(); c.enable(); t = gen(P)[0]; c.disable(); s = io.StringIO(); pstats.Stats(c, stream = s).sort_stats("tottime").print_stats(35); r["cprofile"] = s.getvalue()[-9000:]; r["cprofile_wall_ms"] = round(t * 1e3, 1)
save(); print("GENPROF done", {k: v for k, v in r["profile"].items() if k != "ops"}, flush = True)
