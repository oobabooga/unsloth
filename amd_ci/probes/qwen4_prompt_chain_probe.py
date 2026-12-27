#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Runs the released ROCm llama-server with the environment that THIS checkout plans for Qwen4 UD-Q4_K_XL
on a 16 GB gfx1201 card (its row of golden.txt) and records replies and the prompt chain counters. Observes only."""
import argparse, json, os, re, shutil, socket, subprocess, tarfile, time, urllib.request
from pathlib import Path

REL = "b13683-mix-c46bd51"
HF = "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-Q4_K_XL/"
PARTS = [f"Qwen4-35B-A3B-UD-Q4_K_XL-0000{i}-of-00002.gguf" for i in (1, 2)]
ROW = "rocm-linux|qwen4_35b_a3b_q4kxl|v16|g4|r64|auto "


def fetch(url, dest):
    if not dest.exists():
        tmp = dest.with_suffix(".part")
        subprocess.run(["curl", "-fsSL", "--retry", "5", "--retry-all-errors", "-C", "-", "-o", str(tmp), url], check = True)
        tmp.replace(dest)
    return dest


def post(url, d):
    r = urllib.request.Request(url, json.dumps(d).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout = 1200))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True, type = Path)
    ap.add_argument("--out", required = True, type = Path)
    a, _ = ap.parse_known_args()
    cache = Path(os.environ.get("AMD_CI_WORK") or a.out.parent.parent) / "q4chain_cache"
    cache.mkdir(parents = True, exist_ok = True)
    mem = {l.split(":")[0]: int(l.split()[1]) >> 10 for l in open("/proc/meminfo")}
    obs = {"ram_mib": mem["MemTotal"], "avail_mib": mem["MemAvailable"], "disk_gb": shutil.disk_usage(cache).free >> 30, "cases": []}
    golden = (a.checkout / "studio/backend/tests/fixtures/launch_plan/golden.txt").read_text()
    row = next(l for l in golden.splitlines() if l.startswith(ROW))
    env = dict(x.split("=", 1) for x in row.split(" env=")[1].split()[0].split(","))
    obs["env"] = env
    a.out.write_text(json.dumps(obs))
    b = cache / "bundle"
    if not (b / ".done").exists():
        t = fetch(f"https://github.com/unslothai/llama.cpp/releases/download/{REL}/app-{REL}-linux-x64-rocm-gfx1151.tar.gz", cache / "b.tgz")
        b.mkdir(exist_ok = True)
        tarfile.open(t).extractall(b, filter = "data")
        (b / ".done").write_text("")
    exe = next(p for p in b.rglob("llama-server") if p.is_file())
    model = [fetch(HF + p, cache / p) for p in PARTS][0]
    s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close()
    cmd = [str(exe), "-m", str(model), "--host", "127.0.0.1", "--port", str(port), "--parallel", "2", "--flash-attn", "on",
           "--no-context-shift", "-c", "145920", "--ubatch-size", "1024", "--cache-ram", "1024", "--kv-unified", "--jinja", "--verbosity", "4",
           "--cache-type-k", "q8_0", "--cache-type-v", "q8_0", "--spec-type", "draft-mtp", "--spec-draft-n-max", "2",
           "--spec-draft-sampling", "probabilistic", "--ctx-checkpoints", "26", "--load-mode", "none", "--lazy-mode", "off",
           # This card has more memory than 16 GB, so the experts are kept in RAM by flags instead of by the fit.
           "--fit", "off", "-ngl", "99", "--cpu-moe", "--moe-cache-mib", "5000"]
    full = {k: v for k, v in os.environ.items() if not k.startswith(("LLAMA_", "GGML_"))}
    full.update(env, LD_LIBRARY_PATH = str(exe.parent))
    log = a.out.parent / f"{a.state}_server.log"
    with open(log, "w") as lf:
        p = subprocess.Popen(cmd, stdout = lf, stderr = subprocess.STDOUT, env = full)
        try:
            u = f"http://127.0.0.1:{port}"
            for _ in range(900):
                if p.poll() is not None:
                    break
                try:
                    obs["ready"] = urllib.request.urlopen(u + "/health", timeout = 3).status == 200
                    break
                except Exception:
                    time.sleep(1)
            if obs.get("ready"):
                # A file that is the same in every state.
                text = "\n".join(f"Record {i}: the value of item {i * 7919 % 10007} is {i * i % 9973}, seen by station {i % 41}." for i in range(4000))
                toks = post(u + "/tokenize", {"content": text})["tokens"]
                at = 0
                for n in (8000, 8000, 8000, 16000, 16000, 32000):
                    r = post(u + "/completion", {"prompt": toks[at:at + n], "n_predict": 128, "temperature": 0, "seed": 1,
                                                 "cache_prompt": False, "ignore_eos": True, "n_probs": 1})
                    at += n
                    t = r["timings"]
                    obs["cases"].append({"n": n, "prompt_n": t["prompt_n"], "prompt_ms": t["prompt_ms"], "tg": t["predicted_per_second"],
                                         "text": r["content"], "logprobs": [c.get("logprob") for c in r.get("completion_probabilities", [])]})
        except Exception as e:
            obs["error"] = repr(e)[:400]
        finally:
            p.terminate()
            try:
                p.wait(60)
            except subprocess.TimeoutExpired:
                p.kill(); p.wait()
    obs["exit_code"] = p.returncode
    lines = log.read_text(errors = "replace").splitlines()
    obs["chain"] = [l[-400:] for l in lines if "PROMPT_CHAIN" in l or "PROMPT_IDS_ONCE" in l or "prompt chain" in l][-12:]
    obs["buffers"] = [l[-200:] for l in lines if re.search(r"buffer size", l)][:20]
    obs["tail"] = [l[-300:] for l in lines[-15:]]
    a.out.write_text(json.dumps(obs, indent = 1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
