#!/usr/bin/env python3
"""Probe: what Studio's Strix Halo rule decides for each launch, and what the released llama-server does with it.

Arm "plan" sets GGML_HIP_FA_STEP_SKIP when the checkout's rule says so; arm "off" never sets it. At the base both
arms are the same launch wherever the rule refuses it, which gives the noise. Observes only."""
from __future__ import annotations
import argparse, json, os, random, socket, subprocess, sys, tarfile, time, urllib.request
from pathlib import Path

REL = "b13729-mix-e7aa4c8"
HF = "https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/main/"
DRAFT = "dspark-Inkling-2-Mini-Q8_0.gguf"
CONFIGS = [("IQ2_XXS", False), ("Q3_K_XL", False), ("IQ2_XXS", True)]
ENV = {"GGML_HIP_PROMPT_GFX11": "1", "GGML_HIP_MM_F32_WMMA": "1", "LLAMA_SERVER_CKPT_MIN_SPAN": "64",
       "LLAMA_INKLING_DENSE_NMAX": "8", "GGML_HIP_FA_128_BANDED": "1", "GGML_HIP_MOE_FFN_SITU": "1",
       "LLAMA_INKLING_BANDED_CAUSAL_SEQS": "1", "LLAMA_SERVER_PROMPT_SHARE": "25"}


def fetch(url, dest):
    if not dest.exists():
        tmp = dest.with_suffix(".part")
        subprocess.run(["curl", "-fsSL", "--retry", "5", "-C", "-", "-o", str(tmp), url], check = True, timeout = 2400)
        tmp.replace(dest)
    return dest


def prompt(seed, n):
    r = random.Random(seed)
    who, did, what = ["Mara", "Tom", "Ines", "Karl", "Yuki", "Omar"], ["sold", "painted", "lost", "repaired", "shipped"], ["a boat", "two lamps", "the old clock", "nine chairs", "a red bike"]
    return "\n".join(f"Day {i}: {r.choice(who)} {r.choice(did)} {r.choice(what)} for {r.randint(10, 999)} coins."
                     for i in range(n)) + "\n\nDescribe what happened in these notes, person by person."


CHATS = [("short", prompt(1, 4)), ("long_a", prompt(2, 900)), ("long_b", prompt(3, 900)), ("short_after", prompt(4, 4))]


def serve(bundle, cmd, env, log):
    s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close()
    full = dict(os.environ)
    full.pop("GGML_HIP_FA_STEP_SKIP", None)
    full.update(env)
    full["LD_LIBRARY_PATH"] = f"{bundle}:{full.get('LD_LIBRARY_PATH', '')}"
    out = {"ready": False, "chats": {}}
    with open(log, "w") as lf:
        p = subprocess.Popen([*cmd, "--host", "127.0.0.1", "--port", str(port)], stdout = lf,
                             stderr = subprocess.STDOUT, env = full, cwd = str(bundle))
        try:
            for _ in range(600):
                if p.poll() is not None:
                    break
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout = 2) as r:
                        out["ready"] = r.status == 200
                        if out["ready"]:
                            break
                except Exception:  # noqa: BLE001
                    pass
                time.sleep(0.5)
            for slot, (name, text) in enumerate(CHATS if out["ready"] else []):
                body = {"messages": [{"role": "user", "content": text}], "max_tokens": 256, "temperature": 0,
                        "seed": 1, "id_slot": slot, "cache_prompt": True}
                req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(),
                                             {"Content-Type": "application/json"})
                try:
                    with urllib.request.urlopen(req, timeout = 900) as r:
                        got = json.loads(r.read())
                    m, t = got["choices"][0]["message"], got.get("timings") or {}
                    out["chats"][name] = {"text": (m.get("reasoning_content") or "") + "|" + (m.get("content") or ""),
                                          **{k: t.get(k) for k in ("prompt_n", "prompt_per_second", "predicted_n",
                                                                   "predicted_per_second", "draft_n", "draft_n_accepted")}}
                except Exception as e:  # noqa: BLE001
                    out["chats"][name] = {"error": repr(e)[:300]}
            out["alive"] = p.poll() is None
        finally:
            if p.poll() is None:
                p.terminate()
                try:
                    p.wait(30)
                except subprocess.TimeoutExpired:
                    p.kill(); p.wait()
    log_text = Path(log).read_text(errors = "replace")
    out["rocm_buffer"] = "ROCm0 model buffer size" in log_text
    out["tail"] = log_text.splitlines()[-4:]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True, type = Path)
    ap.add_argument("--out", required = True, type = Path)
    a = ap.parse_args()
    sys.path.insert(0, str(a.checkout / "studio" / "backend"))
    from core.inference import llama_cpp as lc

    obs = {"state": a.state, "source": lc.__file__, "configs": {}}
    obs["mem"] = Path("/proc/meminfo").read_text().splitlines()[:3]
    run = a.state in ("base", "head")
    if not run:
        obs["_skipped"] = ["server"]
    cache = Path(os.environ["AMD_CI_WORK"]) / "inkling_cache"
    cache.mkdir(parents = True, exist_ok = True)
    bundle = cache / "bundle"
    if run and not (bundle / ".done").exists():
        arc = fetch(f"https://github.com/unslothai/llama.cpp/releases/download/{REL}/app-{REL}-linux-x64-rocm-gfx1151.tar.gz", cache / "b.tgz")
        bundle.mkdir(exist_ok = True)
        with tarfile.open(arc) as t:
            t.extractall(bundle, filter = "data")
        (bundle / ".done").touch()
    exe = next(iter(bundle.rglob("llama-server")), bundle / "llama-server")
    if run:
        obs["lib_reads_switch"] = any(b"GGML_HIP_FA_STEP_SKIP" in p.read_bytes() for p in exe.parent.glob("libggml-hip*"))
    for quant, draft in CONFIGS:
        model = cache / f"Inkling-2-Mini-UD-{quant}.gguf"
        cmd = [str(exe), "-m", str(model), "--parallel", "4", "--flash-attn", "on", "--no-context-shift", "-c", "131072",
               "-ngl", "-1", "--fit", "off", "--kv-unified", "--jinja", "--verbosity", "4", "--ctx-checkpoints", "10",
               "--chat-template-kwargs", '{"reasoning_effort": "high"}']
        cmd += ["--model-draft", str(cache / DRAFT), "--spec-type", "draft-dspark", "--spec-draft-n-max", "2",
                "--spec-draft-n-ubatch", "64"] if draft else ["--spec-default", "--load-mode", "none"]
        if run:
            fetch(HF + model.name, model)
            fetch(HF + DRAFT, cache / DRAFT)
        cfg = {"plan_sets_switch": bool(lc._inkling2_step_skip_strix(cmd, dict(ENV))), "runs": []}
        obs["configs"][f"{quant}{'+dspark' if draft else ''}"] = cfg
        for rep in range({"base": 1, "head": 2}.get(a.state, 0)):
            for arm in ("plan", "off") if rep % 2 == 0 else ("off", "plan"):
                env = {**ENV, **({"GGML_HIP_FA_STEP_SKIP": "1"} if arm == "plan" and cfg["plan_sets_switch"] else {})}
                log = a.out.parent / f"{a.state}_{quant}_{int(draft)}_{arm}{rep}.log"
                cfg["runs"].append({"arm": arm, "rep": rep, **serve(exe.parent, cmd, env, log)})
                a.out.write_text(json.dumps(obs, indent = 1))
    a.out.write_text(json.dumps(obs, indent = 1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
