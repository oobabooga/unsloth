#!/usr/bin/env python3
"""Boots this checkout's Studio server on the GPU and runs, over its HTTP API:
responses_only  the train_responses_only journey's API steps (streaming refusal, 5 step LoRA run, adapter on disk)
parallel        the parallel journey's API steps (two overlapping streams, cancel one, chat while training, stop)
grpo / dpo / kto  2 step runs on JSONL chats whose reasoning first appears after row 1000
mapping         what this checkout's dataset mapping hands the trainer, rendered with the model's chat template
Observes only; criteria/studio_rl.py judges."""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import traceback
import urllib.error
import urllib.request
import uuid
from pathlib import Path

GEMMA, GGUF, QWEN = "unsloth/gemma-3-270m-it", ("unsloth/gemma-3-270m-it-GGUF", "UD-Q4_K_XL"), "unsloth/Qwen3-0.6B"
CANARY, PW = "__REGRESS_CANARY__", "amd-ci-probe-pw-1"
TERMINAL = {"completed", "error", "stopped"}
LONG = "List the numbers from 1 to 120 separated by commas."
REASON = "HISTREASON check the product with the calculator"

U = lambda c: {"role": "user", "content": c}
A = lambda c, **k: dict(role = "assistant", content = c, **k)
PLAIN = [U("What is 2 plus 2?"), A("4")]
HIST = [U("What is 17 times 23?"), A("Which base?", reasoning_content = REASON), U("Ten."), A("391")]
GRPO_ROWS = [{"messages": PLAIN}] * 1000 + [{"messages": HIST}] * 8
PAIR_ROWS = [{"chosen": PLAIN, "rejected": [PLAIN[0], A("5")]}] * 1000 + [
    {"chosen": [PLAIN[0], A("4", reasoning_content = REASON)], "rejected": [PLAIN[0], A("5")]}] * 8

MAPPING = r'''
import json, sys
sys.path.insert(0, sys.argv[1] + "/studio/backend")
import datasets
from datasets import load_dataset
from transformers import AutoTokenizer
from core.training import grpo, preference
out = {"datasets": datasets.__version__, "module": grpo.__file__}
tok = AutoTokenizer.from_pretrained(sys.argv[4])
def load(p): return load_dataset("json", data_files = p, split = "train")
def attempt(name, fn):
    try: out[name] = fn()
    except Exception as e: out[name] = {"error": f"{type(e).__name__}: {str(e).splitlines()[0][:160]}"}
def g():
    src = load(sys.argv[2]); ds = grpo.build_prompt_dataset(src, rewards = [{"type": "numeric_match"}])[0]
    text = tok.apply_chat_template(ds[-1]["prompt"], tokenize = False, add_generation_prompt = True)
    return {"rows": len(ds), "source_type": str(src.features)[:200], "message": ds[-1]["prompt"][1], "answer": ds[-1]["answer"],
            "first_prompt": tok.apply_chat_template(ds[0]["prompt"], tokenize = False, add_generation_prompt = True)}
def p(method):
    ds = preference.build_preference_dataset(load(sys.argv[3]), method)[0]
    row = ds[-1] if method == "dpo" else ds[-2]
    return {"rows": len(ds), "reply": row["chosen" if method == "dpo" else "completion"][-1], "json_type": "Json" in str(ds.features)}
attempt("grpo", g); attempt("dpo", lambda: p("dpo")); attempt("kto", lambda: p("kto"))
open(sys.argv[5], "w", encoding = "utf-8").write(json.dumps(out))
'''


class Studio:
    def __init__(self, checkout, work, installed):
        self.home = work / "home"
        shutil.rmtree(self.home, ignore_errors = True)
        self.home.mkdir(parents = True)
        for e in (installed.iterdir() if installed and installed.is_dir() else ()):
            if e.name in ("unsloth_studio", "bin", "llama.cpp", "assets_shared") or e.name.startswith((".venv", "llama")):
                (self.home / e.name).symlink_to(e)
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        self.log = work / "studio.log"
        env = {**os.environ, "UNSLOTH_STUDIO_HOME": str(self.home), "UNSLOTH_DISABLE_TELEMETRY": "1"}
        self.proc = subprocess.Popen(
            [sys.executable, str(checkout / "studio/backend/run.py"), "--host", "127.0.0.1", "--port", str(self.port), "--api-only"],
            stdout = self.log.open("w"), stderr = subprocess.STDOUT, env = env, start_new_session = True)
        self.token = None
        deadline = time.time() + 600
        while True:
            try:
                if self.call("GET", "/api/health", timeout = 10)[0] == 200:
                    break
            except OSError:
                pass
            if self.proc.poll() is not None or time.time() > deadline:
                raise RuntimeError("Studio did not start: " + self.log.read_text(encoding = "utf-8", errors = "replace")[-1500:])
            time.sleep(2)
        boot = self.home / "auth" / ".bootstrap_password"
        for _ in range(60):
            if boot.exists():
                break
            time.sleep(1)
        old = boot.read_text(encoding = "utf-8").strip()
        self.token = self.need("POST", "/api/auth/login", {"username": "unsloth", "password": old})["access_token"]
        self.token = self.need("POST", "/api/auth/change-password", {"current_password": old, "new_password": PW})["access_token"]

    def open(self, method, path, body = None, timeout = 600):
        h = {"Content-Type": "application/json"}
        if self.token:
            h["Authorization"] = f"Bearer {self.token}"
        r = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", method = method, headers = h,
                                   data = None if body is None else json.dumps(body).encode())
        return urllib.request.urlopen(r, timeout = timeout)

    def call(self, *a, **k):
        try:
            with self.open(*a, **k) as r:
                code, raw = r.status, r.read()
        except urllib.error.HTTPError as e:
            code, raw = e.code, e.read()
        try:
            return code, json.loads(raw or b"{}")
        except ValueError:
            return code, raw.decode(errors = "replace")[:500]

    def need(self, *a, **k):
        code, d = self.call(*a, **k)
        if code != 200:
            raise RuntimeError(f"{a[0]} {a[1]} -> {code}: {str(d)[:500]}")
        return d

    def stop(self):
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try:
                os.killpg(self.proc.pid, sig)
                self.proc.wait(timeout = 30)
            except (ProcessLookupError, subprocess.TimeoutExpired):
                pass


def body(ds, model, **over):
    b = {"model_name": model, "training_type": "LoRA/QLoRA", "format_type": "chatml", "local_datasets": [str(ds)],
         "project_name": "amd-ci-probe", "load_in_4bit": False, "max_seq_length": 512, "max_steps": 5, "num_epochs": 0,
         "batch_size": 2, "gradient_accumulation_steps": 1, "learning_rate": "2e-4", "lora_r": 8, "lora_alpha": 16,
         "save_steps": 10000, "random_seed": 3407, "train_on_completions": True, "warmup_steps": 0}
    b.update(over)
    return b


def wait(s, phases, limit):
    t = time.time()
    while time.time() - t < limit:
        st = s.need("GET", "/api/train/status")
        if st.get("phase") in phases:
            return st
        time.sleep(1)
    raise RuntimeError(f"still {st.get('phase')} after {limit}s: {str(st)[:300]}")


def train(s, b, limit = 1500):
    t = time.time()
    code, d = s.call("POST", "/api/train/start", b)
    if code != 200:
        return {"phase": "refused", "error": f"{code}: {str(d)[:500]}"}
    wait(s, TERMINAL | {"training", "loading_model", "loading_dataset", "configuring", "preparing"}, 300)
    st = wait(s, TERMINAL, limit)
    loss = (st.get("metric_history") or {}).get("loss") or []
    out = (st.get("details") or {}).get("output_dir") or st.get("output_dir")
    w = Path(out) / "adapter_model.safetensors" if out else None
    r = {"phase": st.get("phase"), "error": st.get("error"), "message": st.get("message") if st.get("phase") != "completed" else None,
         "losses": loss, "finite": bool(loss) and all(isinstance(x, (int, float)) and math.isfinite(x) for x in loss),
         "adapter_bytes": w.stat().st_size if w and w.is_file() else 0, "wall_s": round(time.time() - t, 1)}
    s.call("POST", "/api/train/reset", {})
    return r


def stream(s, prompt, res, cancel_id = None, started = None, max_tokens = 256):
    b = {"model": "default", "stream": True, "max_tokens": max_tokens, "temperature": 0.0, "seed": 3407, "messages": [U(prompt)]}
    if cancel_id:
        b["cancel_id"] = cancel_id
    t, first, n, fin = time.monotonic(), None, 0, None
    try:
        with s.open("POST", "/api/inference/chat/completions", b) as r:
            for line in r:
                line = line.decode(errors = "replace").strip()
                if not line.startswith("data:") or line[5:].strip() == "[DONE]":
                    continue
                try:
                    ch = (json.loads(line[5:]).get("choices") or [{}])[0]
                except ValueError:
                    continue
                if (ch.get("delta") or {}).get("content"):
                    n += 1
                    first = first or time.monotonic()
                    if started:
                        started.set()
                fin = ch.get("finish_reason") or fin
        res.update(status = 200)
    except Exception as e:  # noqa: BLE001
        res.update(error = f"{type(e).__name__}: {e}")
    res.update(first = first, end = time.monotonic(), chunks = n, finish = fin)


def responses_only(s, ds):
    bad = body(ds, GEMMA, hf_dataset = "trl-lib/Capybara", dataset_streaming = True)
    bad.pop("local_datasets")
    code, d = s.call("POST", "/api/train/start", bad)
    mark = s.log.stat().st_size
    r = train(s, body(ds, GEMMA))
    text = s.log.read_bytes()[mark:].decode(errors = "replace")
    for p in (s.home / "logs").rglob("*.log"):
        text += p.read_text(encoding = "utf-8", errors = "replace")
    return {**r, "streaming_refused": code == 422 and "train_on_completions" in str(d),
            "masking_configured": "rain on responses only" in text}


def parallel(s, ds):
    o = {}
    s.need("POST", "/api/inference/load", {"model_path": GGUF[0], "gguf_variant": GGUF[1], "max_seq_length": 4096, "n_parallel": 2}, timeout = 1200)
    t = time.time()
    while True:
        st = s.need("GET", "/api/inference/status")
        if st.get("loaded") and not st.get("loading"):
            break
        if time.time() - t > 600:
            raise RuntimeError(f"GGUF never loaded: {str(st)[:300]}")
        time.sleep(1)
    o["slots"] = st.get("parallel_slots")
    a, b = {}, {}
    ts = [threading.Thread(target = stream, args = (s, LONG, a)), threading.Thread(target = stream, args = (s, "Name ten colours, one per line.", b))]
    [x.start() for x in ts]; [x.join() for x in ts]
    o["two_streams"] = bool(a.get("chunks") and b.get("chunks") and a["first"] < b["end"] and b["first"] < a["end"])
    a, b, cid, ev = {}, {}, str(uuid.uuid4()), threading.Event()
    ts = [threading.Thread(target = stream, args = (s, LONG, a, cid, ev, 512)), threading.Thread(target = stream, args = (s, LONG, b, None, None, 512))]
    [x.start() for x in ts]
    ev.wait(20)
    s.need("POST", "/api/inference/cancel", {"cancel_id": cid})
    [x.join() for x in ts]
    o["cancel_one"] = b.get("finish") in ("stop", "length") and a["chunks"] < b["chunks"]
    o["cancel_chunks"] = [a["chunks"], b["chunks"]]
    d = s.need("POST", "/api/train/start", body(ds, GEMMA, max_steps = 200))
    st = wait(s, TERMINAL | {"training"}, 900)
    o["train_live"] = st.get("phase") == "training"
    code, c = s.call("POST", "/api/inference/chat/completions", {"model": "default", "messages": [U("Say ok.")], "max_tokens": 8, "temperature": 0.0, "stream": False})
    served = code == 200 and bool((((c.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip())
    o["chat_during_training"] = "served" if served else "refused_409" if code == 409 and "training" in str(c).lower() else f"{code}: {str(c)[:300]}"
    s.call("POST", "/api/train/stop", {"save": False, "expected_job_id": d.get("job_id")})
    o["stop_phase"] = wait(s, TERMINAL | {"idle"}, 300).get("phase")
    for m in s.need("GET", "/api/inference/status").get("loaded") or []:
        s.call("POST", "/api/inference/unload", {"model_path": m})
    s.call("POST", "/api/train/reset", {})
    return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True, type = Path)
    ap.add_argument("--out", required = True, type = Path)
    ap.add_argument("--only", default = "mapping,responses_only,parallel,grpo,dpo,kto")
    args = ap.parse_args()
    checkout, only = args.checkout.resolve(), args.only.split(",")
    work = args.out.resolve().parent / f"studio_{args.state}"
    work.mkdir(parents = True, exist_ok = True)
    obs = {"state": args.state, "checkout": str(checkout)}
    try:
        code = ("import json,torch;c=torch.cuda.is_available();print('@@'+json.dumps(dict(torch=torch.__version__,hip=getattr(torch.version,'hip',None),"
                "gpu_available=c,arch=getattr(torch.cuda.get_device_properties(0),'gcnArchName','') if c else '',bf16=c and torch.cuda.is_bf16_supported())))")
        r = subprocess.run([sys.executable, "-c", code], capture_output = True, text = True)
        obs.update(json.loads(r.stdout.split("@@")[1]))
    except Exception as e:  # noqa: BLE001
        obs["torch_error"] = f"{type(e).__name__}: {e}"

    def part(name, fn):
        if name not in only:
            return
        t = time.time()
        try:
            obs[name] = fn()
        except Exception as e:  # noqa: BLE001
            obs[name] = {"error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()[-900:]}
        print(f"[{args.state}] {name} {time.time() - t:.0f}s {json.dumps(obs[name], default = str)[:700]}", flush = True)

    installed = Path(os.environ["UNSLOTH_STUDIO_HOME"]) if os.environ.get("UNSLOTH_STUDIO_HOME") else None
    s = None
    try:
        s = Studio(checkout, work, installed)
        up = s.home / "assets" / "datasets" / "uploads"
        up.mkdir(parents = True, exist_ok = True)
        def jsonl(n, rows):
            (up / n).write_text("\n".join(map(json.dumps, rows)) + "\n", encoding = "utf-8")
            return up / n
        chat = jsonl("chat.jsonl", [{"messages": [{"role": "system", "content": "You are the regress canary bot."},
                                                  U(f"Question {i}: what is the canary?"), A(CANARY)]} for i in range(16)])
        g, p = jsonl("grpo.jsonl", GRPO_ROWS), jsonl("pairs.jsonl", PAIR_ROWS)

        def mapping():
            (work / "mapping.py").write_text(MAPPING, encoding = "utf-8")
            r = subprocess.run([sys.executable, str(work / "mapping.py"), str(checkout), str(g), str(p), QWEN, str(work / "mapping.json")],
                               capture_output = True, text = True, env = {**os.environ, "HF_DATASETS_CACHE": str(work / "ds")})
            if r.returncode:
                raise RuntimeError(r.stderr[-800:])
            return json.loads((work / "mapping.json").read_text(encoding = "utf-8"))
        part("mapping", mapping)
        part("responses_only", lambda: responses_only(s, chat))
        part("parallel", lambda: parallel(s, chat))
        rl = dict(max_steps = 2, train_on_completions = False)
        part("grpo", lambda: train(s, body(g, QWEN, **rl, rl_method = "grpo", grpo = {
            "num_generations": 2, "max_completion_length": 32, "rewards": [{"type": "numeric_match"}, {"type": "length_penalty", "target_chars": 20}]})))
        for m in ("dpo", "kto"):
            part(m, lambda: train(s, body(p, QWEN, **rl, rl_method = m)))
    except Exception as e:  # noqa: BLE001
        obs["studio_error"] = f"{type(e).__name__}: {e}"
        print(traceback.format_exc(), flush = True)
    finally:
        if s:
            s.stop()
            shutil.rmtree(s.home / "outputs", ignore_errors = True)
    args.out.write_text(json.dumps(obs, indent = 2, default = str), encoding = "utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
