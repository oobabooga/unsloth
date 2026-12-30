"""Loads Qwen3.5 0.8B / 2B as Studio's Auto does and records the launch and the writing speed."""
import argparse, hashlib, json, os, re, statistics as st, sys, threading, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ap = argparse.ArgumentParser()
for n in ("--state", "--checkout", "--out"):
    ap.add_argument(n, required=True)
a = ap.parse_args()
sys.path.insert(0, str(Path(a.checkout) / "studio" / "backend"))
import psutil  # noqa: E402
from huggingface_hub import hf_hub_download  # noqa: E402
import core.inference.llama_cpp as lc  # noqa: E402

FLOOR_MIB = 512
MODELS = (("unsloth/Qwen3.5-0.8B-MTP-GGUF", "Qwen3.5-0.8B-UD-Q4_K_XL.gguf"),
          ("unsloth/Qwen3.5-2B-MTP-GGUF", "Qwen3.5-2B-UD-Q4_K_XL.gguf"))
CODE = "\n".join(f"def handler_{i}(request, value={i}):\n    return request.apply(value + {i * 7 % 31})" for i in range(40))
WRITE = ["Write a Python class for a bank account with deposits, withdrawals and a history.",
         "Write a short story about a lighthouse keeper who finds a map.",
         "Explain how a refrigerator works, step by step."]
COPY = f"Rename `value` to `amount` everywhere in this code and print all of it:\n{CODE}"
LONG = " ".join(f"Item {i}: the {('red', 'blue', 'green')[i % 3]} crate holds {i * 7 % 101} parts." for i in range(560))


def post(b, prompt, n=256):
    body = {"prompt": f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
            "n_predict": n, "temperature": 0, "seed": 1, "cache_prompt": False}
    req = urllib.request.Request(b.base_url + "/completion", json.dumps(body).encode(),
                                 {"Content-Type": "application/json", **(b._auth_headers or {})})
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.load(r)


obs = {"state": a.state, "module": lc.__file__, "platform": sys.platform, "loads": []}
obs["binary"] = lc.LlamaCppBackend._find_llama_server_binary()
low = [1 << 40]
current = [None]


def watch():
    while True:
        mib = psutil.virtual_memory().available / 2**20
        low[0] = min(low[0], mib)
        if mib < FLOOR_MIB and current[0] is not None:
            current[0].kill()
        time.sleep(0.2)


threading.Thread(target=watch, daemon=True).start()
for rep in range(3):
    for repo, name in MODELS:
        r = {"model": name, "rep": rep}
        try:
            path = hf_hub_download(repo, name)
            b = lc.LlamaCppBackend()
            r["backend_kind"] = b._mtp_draft_gpu_backend()
            r["archs"] = {str(k): v for k, v in b._rocm_arch_by_physical_id().items()}
            t = time.time()
            r["loaded"] = b.load_model(lc.GgufLoadIntent(
                model_identifier=repo, gguf_path=path, n_ctx=0, max_seq_length_auto_derived=True,
                speculative_type="auto", n_parallel=4, n_parallel_from_default=True))
            r["load_s"] = round(time.time() - t, 1)
            p = psutil.Process(b._process.pid)
            current[0] = p
            cmd = p.cmdline()
            r["spec_type"] = next((cmd[i + 1] for i, c in enumerate(cmd) if c == "--spec-type"), None)
            r["draft_n_max"] = next((cmd[i + 1] for i, c in enumerate(cmd) if c == "--spec-draft-n-max"), None)
            r["ctx"] = next((cmd[i + 1] for i, c in enumerate(cmd) if c in ("-c", "--ctx-size")), None)
            r["np"] = next((cmd[i + 1] for i, c in enumerate(cmd) if c in ("-np", "--parallel")), None)
            try:
                r["env"] = {k: v for k, v in p.environ().items() if re.match(r"LLAMA_(MTP|SPEC|SHARE|LOGITS)", k)}
            except psutil.Error as e:
                r["env"] = {"unread": type(e).__name__}
            r["status"] = b.speculative_type
            post(b, "Say hello.", 16)
            out = [post(b, q) for q in WRITE]
            r["write_tps"] = [round(o["timings"]["predicted_per_second"], 1) for o in out]
            r["drafted"] = [o["timings"].get("draft_n") for o in out]
            r["accepted"] = [o["timings"].get("draft_n_accepted") for o in out]
            o = post(b, COPY, 700)
            r["copy_tps"] = round(o["timings"]["predicted_per_second"], 1)
            out.append(o)
            r["prompt_tps"] = [round(post(b, f"{i} {LONG} Sum up.", 1)["timings"]["prompt_per_second"], 1) for i in range(3)]
            t = time.time()
            with ThreadPoolExecutor(4) as ex:
                four = list(ex.map(lambda q: post(b, q), WRITE + ["Write a letter to a friend about spring."]))
            r["four_tps"] = round(sum(x["timings"]["predicted_n"] for x in four) / (time.time() - t), 1)
            r["hash"] = [hashlib.sha256(o["content"].encode()).hexdigest()[:10] for o in out]
            r["text"] = [o["content"][:300] for o in out]
        except Exception as e:  # noqa: BLE001
            r["error"] = f"{type(e).__name__}: {e}"[:600]
        finally:
            current[0] = None
            try:
                b.unload_model()
            except Exception:  # noqa: BLE001
                pass
        obs["loads"].append(r)
        print(json.dumps({k: v for k, v in r.items() if k != "text"}), flush=True)
obs["lowest_available_mib"] = round(low[0])
Path(a.out).write_text(json.dumps(obs, indent=1), encoding="utf-8")
