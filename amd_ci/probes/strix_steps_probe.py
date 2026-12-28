#!/usr/bin/env python3
"""Probe (unsloth#27658): the env this checkout's Studio gives llama-server on gfx1151, then greedy
MTP writing with that env against the same env with the switches off. Observes only."""
from __future__ import annotations

import argparse, hashlib, json, os, socket, subprocess, sys, tarfile, time, urllib.request
from pathlib import Path

SWITCHES = ("GGML_HIP_STEP_FUSE", "LLAMA_RS_PENDING_FIRST", "GGML_CUDA_GET_ROWS_JOIN", "GGML_CUDA_INPUT_BATCH", "GGML_HIP_MMVQ_WIDE")
HF = "https://huggingface.co/unsloth/"
MODELS = {
    "qwen4": ("qwen4exp", [HF + "Qwen4-35B-A3B-GGUF/resolve/main/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-0000%d-of-00002.gguf" % i for i in (1, 2)], "UNSLOTH_HIP_STEP_FUSE", 256),
    "qwen38_27b": ("qwen35", [HF + "Qwen3.8-27B-GGUF/resolve/main/Qwen3.8-27B-UD-Q4_K_XL.gguf"], "UNSLOTH_HIP_MMVQ_WIDE", 128),
}
PROMPTS = {
    "code": "Write a Python class for an LRU cache with get and put, then explain each method.\n\n",
    "prose": "The lighthouse keeper had not spoken to anyone in eleven days when the boat arrived.",
    "math": "Problem: find all integer solutions of x^2 - 7y^2 = 1 with x < 1000. Solution, step by step:\n",
    "chinese": "请详细介绍一下长城的历史，包括各个朝代的修建情况。\n",
}
LONG = "The quick brown fox jumps over the lazy dog near the old stone riverbank. " * 500 + "\nSummary:"


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def fetch(url, dest):
    if not dest.exists():
        part = dest.with_name(dest.name + ".part")
        subprocess.run(["curl", "-fsSL", "--retry", "8", "--retry-all-errors", "-C", "-", "-o", str(part), url], check = True)
        part.replace(dest)
    return dest


def used_mib():
    names = ("mem_info_vram_used", "mem_info_gtt_used")
    return sum(int(p.read_text()) for n in names for p in Path("/sys/class/drm").glob(f"card*/device/{n}")) >> 20


def post(url, body):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout = 900) as r:
        return json.loads(r.read())


def serve(cmd, env, log, n_predict):
    res = {"ready": False, "cases": {}, "used_before_mib": used_mib()}
    with open(log, "w") as lf:
        proc = subprocess.Popen(cmd, stdout = lf, stderr = subprocess.STDOUT, env = env)
        base = "http://127.0.0.1:" + cmd[cmd.index("--port") + 1]
        try:
            for _ in range(1200):
                if proc.poll() is not None:
                    break
                try:
                    if urllib.request.urlopen(base + "/health", timeout = 2).status == 200:
                        res["ready"] = True
                        break
                except Exception:
                    time.sleep(0.5)
            if res["ready"]:
                ask = {"temperature": 0, "cache_prompt": False}
                post(base + "/completion", {**ask, "prompt": PROMPTS["code"], "n_predict": 32})
                for _ in range(2):
                    for name, prompt in PROMPTS.items():
                        r = post(base + "/completion", {**ask, "prompt": prompt, "n_predict": n_predict})
                        t = r["timings"]
                        c = res["cases"].setdefault(name, {"sha": [], "tps": [], "draft": [], "text": r["content"][:160]})
                        c["sha"].append(sha(r["content"]))
                        c["tps"].append(round(t["predicted_per_second"], 3))
                        c["draft"].append([t.get("draft_n"), t.get("draft_n_accepted")])
                r = post(base + "/completion", {**ask, "prompt": LONG, "n_predict": 32})
                res["long"] = {"n": r["timings"]["prompt_n"], "pp": round(r["timings"]["prompt_per_second"], 2), "sha": sha(r["content"])}
                res["used_mib"] = used_mib()
        except Exception as e:
            res["error"] = repr(e)[:300]
        finally:
            res["alive_after"] = proc.poll() is None
            proc.terminate()
            try:
                proc.wait(20)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
    text = Path(log).read_text(errors = "replace")
    res["on_rocm"] = "ROCm0 model buffer size" in text
    res["tail"] = text.splitlines()[-6:]
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True, type = Path)
    ap.add_argument("--out", required = True, type = Path)
    ap.add_argument("--release", default = "b13683-mix-c46bd51")
    a = ap.parse_args()
    cache = Path(os.environ.get("RUNNER_TEMP") or a.out.parent) / "strix_cache"
    cache.mkdir(parents = True, exist_ok = True)
    sys.path.insert(0, str(a.checkout / "studio" / "backend"))
    import core.inference.llama_cpp as lc

    bundle = cache / "bundle"
    if not bundle.exists():
        arc = fetch(f"https://github.com/unslothai/llama.cpp/releases/download/{a.release}/app-{a.release}-linux-x64-rocm-gfx1151.tar.gz", cache / "b.tgz")
        with tarfile.open(arc) as t:
            t.extractall(cache / "x", filter = "data")
        next((cache / "x").rglob("llama-server")).parent.rename(bundle)
    obs = {"state": a.state, "release": a.release, "module": lc.__file__, "models": {}}
    for name, (arch, urls, switch, n) in MODELS.items():
        files = [fetch(u, cache / u.rsplit("/", 1)[1]) for u in urls]
        runs = []
        for i, arm in enumerate(("auto",) if a.state == "merge" else ("auto", "off", "auto", "off")):
            with socket.socket() as s:
                s.bind(("127.0.0.1", 0))
                port = s.getsockname()[1]
            cmd = [str(bundle / "llama-server"), "-m", str(files[0]), "--host", "127.0.0.1", "--port", str(port), "-c", "16384", "--parallel", "1",
                   "-ngl", "-1", "--fit", "off", "--flash-attn", "on", "--spec-type", "draft-mtp", "--spec-draft-n-max", "2", "-lv", "4"]
            env = {**os.environ, "LD_LIBRARY_PATH": f"{bundle}:{os.environ.get('LD_LIBRARY_PATH', '')}"}
            os.environ.pop(switch, None)
            if arm == "off":
                os.environ[switch] = "off"
            be = lc.LlamaCppBackend()
            be._architecture = arch
            env = be._pin_opt_in_spawn_env(cmd, env, (0,)) or env
            os.environ.pop(switch, None)
            r = serve(cmd, env, a.out.parent / f"{a.state}_{name}_{i}_{arm}.log", n)
            r.update(arm = arm, switches = {k: env[k] for k in SWITCHES if k in env}, backend = be._mtp_draft_gpu_backend(cmd[0]))
            runs.append(r)
        obs["models"][name] = runs
    a.out.write_text(json.dumps(obs, indent = 2, ensure_ascii = False), encoding = "utf-8")


if __name__ == "__main__":
    main()
