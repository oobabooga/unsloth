"""Studio started inside a Python process that later loads its own LoRA models on a GPU: are they freed?
arms: base (merge base) | submitted (freeze even with IPython, as first submitted) | fixed (this head, IPython loaded)."""
import argparse, gc, json, os, sys, time, weakref

p = argparse.ArgumentParser()
p.add_argument("--arm", choices=["base", "submitted", "fixed"], required=True)
p.add_argument("--repo", required=True)
p.add_argument("--home", required=True)
p.add_argument("--port", type=int, required=True)
p.add_argument("--out", required=True)
p.add_argument("--cycles", type=int, default=4)
a = p.parse_args()
os.makedirs(a.home, exist_ok=True)
os.environ["UNSLOTH_STUDIO_HOME"] = a.home
os.environ["UNSLOTH_COMPILE_LOCATION"] = os.path.join(a.home, "cc")
if a.arm != "submitted":
    try:
        import IPython  # noqa: F401
    except ImportError:
        import types
        sys.modules["IPython"] = types.ModuleType("IPython")
        sys.modules["IPython"].get_ipython = lambda: None
sys.path[:0] = [os.path.join(a.repo, "studio", "backend"), a.repo]
from run import run_server

run_server(host="127.0.0.1", port=a.port, silent=True, cloudflare=False, api_only=True)
res = {"arm": a.arm, "python": sys.version.split()[0], "torch_after_start": "torch" in sys.modules, "freeze_after_start": gc.get_freeze_count(), "rows": []}
import torch
import unsloth
from unsloth import FastLanguageModel, FastModel

res["gpu"], res["unsloth_file"] = torch.cuda.get_device_name(0), unsloth.__file__
MODELS = [(FastLanguageModel, "hf-internal-testing/tiny-random-LlamaForCausalLM"), (FastModel, "trl-internal-testing/tiny-Gemma3ForConditionalGeneration")]
refs = []
for i in range(a.cycles):
    for cls, repo in MODELS:
        t0 = time.perf_counter()
        m, t = cls.from_pretrained(repo, max_seq_length=256, dtype=torch.float16, load_in_4bit=False)
        m = cls.get_peft_model(m, r=4, lora_alpha=4, target_modules=["q_proj", "v_proj"])
        load_s = time.perf_counter() - t0
        mb = sum(x.numel() * x.element_size() for x in m.parameters()) / 2**20
        refs.append((weakref.ref(m), weakref.ref(next(m.parameters()))))
        del m, t
        for _ in range(3):
            gc.collect()
        torch.cuda.empty_cache()
        res["rows"].append({"load": len(refs), "model": repo.split("/")[-1], "load_s": round(load_s, 2), "size_mb": round(mb, 2), "models_never_freed": sum(r[0]() is not None for r in refs),
                            "weights_never_freed": sum(r[1]() is not None for r in refs), "gpu_mb": round(torch.cuda.memory_allocated() / 2**20, 2), "frozen": gc.get_freeze_count()})
        print(a.arm, res["rows"][-1], flush=True)
json.dump(res, open(a.out, "w"), indent=1)
os._exit(0)
