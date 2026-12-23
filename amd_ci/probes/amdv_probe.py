#!/usr/bin/env python3
"""Runs amdv_cell.py on two pinned core + zoo pairs, interleaved base / head, all in the `head` state.

Every arm has its own checkouts first on PYTHONPATH (the cell asserts them) and its own HOME / TEMP, so compile caches
never cross arms. Two rounds: each starts with empty caches (cold), then repeats on the caches just made (warm).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
CORE, ZOO = "https://github.com/unslothai/unsloth", "https://github.com/unslothai/unsloth-zoo"
MODELS = {"sft4": "unsloth/Qwen3-1.7B-unsloth-bnb-4bit", "sft16": "unsloth/gemma-3-1b-it",
          "packed": "unsloth/Llama-3.2-1B-Instruct", "grpo": "unsloth/Llama-3.2-1B-Instruct", "moe": "built"}
STEPS = {"sft4": 60, "sft16": 60, "packed": 40, "grpo": 8, "moe": 60}


def build_moe(d: Path, small: bool) -> None:
    code = f"""
import torch, transformers
tok = transformers.AutoTokenizer.from_pretrained({'trl-internal-testing/tiny-Qwen3MoeForCausalLM' if small else 'unsloth/Qwen3-1.7B'!r})
torch.manual_seed(0)
c = transformers.Qwen3MoeConfig(vocab_size = len(tok), hidden_size = {64 if small else 1024}, intermediate_size = {128 if small else 2048},
    moe_intermediate_size = {64 if small else 768}, num_hidden_layers = {2 if small else 6}, num_attention_heads = {2 if small else 16},
    num_key_value_heads = {1 if small else 4}, head_dim = {32 if small else 64}, num_experts = {4 if small else 32}, num_experts_per_tok = {2 if small else 8},
    decoder_sparse_step = 1, max_position_embeddings = 4096, tie_word_embeddings = False, eos_token_id = tok.eos_token_id)
m = transformers.Qwen3MoeForCausalLM(c).to(torch.bfloat16)
m.save_pretrained({str(d)!r}); tok.save_pretrained({str(d)!r})
"""
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "AMD_CI_AUDIT_DIR")}
    subprocess.run([sys.executable, "-c", code], check = True, env = env)


def tree(url: str, sha: str, dst: Path) -> None:
    if (dst / ".git").exists():
        return
    dst.mkdir(parents = True, exist_ok = True)
    g = ["git", "-c", "core.autocrlf=false", "-c", "core.eol=lf", "-c", "core.longpaths=true", "-C", str(dst)]
    subprocess.run(g + ["init", "-q"], check = True)
    for i in range(4):
        if subprocess.run(g + ["fetch", "-q", "--depth", "1", url, sha]).returncode == 0:
            break
        time.sleep(20)
    subprocess.run(g + ["checkout", "-q", "FETCH_HEAD"], check = True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True)
    ap.add_argument("--out", required = True, type = Path)
    ap.add_argument("--python", default = sys.executable)
    ap.add_argument("--cells", default = "sft4")
    ap.add_argument("--arms", default = "", help = "name=coresha:zoosha, ...")
    ap.add_argument("--rounds", type = int, default = 2)
    ap.add_argument("--trees", default = "", help = "dry run: name=coredir:zoodir, ...")
    ap.add_argument("--cold-only", action = "store_true")
    ap.add_argument("--small", action = "store_true")
    ap.add_argument("--env", default = "", help = "K=V;K=V for every arm")
    ap.add_argument("--budget-min", type = float, default = 200)
    args = ap.parse_args()
    out = args.out.resolve()
    d = out.parent
    obs: dict = {"state": args.state, "checkout": args.checkout, "runs": []}
    if args.state != "head":
        out.write_text(json.dumps(obs), encoding = "utf-8")
        return 0
    t_end = time.time() + args.budget_min * 60
    work = Path(os.environ.get("AMD_CI_WORK") or d) / "amdv"
    work.mkdir(parents = True, exist_ok = True)
    arms = {}
    for part in (args.trees or args.arms).split(","):
        name, pair = part.split("=", 1)
        c, z = pair.split(":", 1)
        if args.trees:
            arms[name] = (Path(c), Path(z))
        else:
            arms[name] = (work / f"core_{name}", work / f"zoo_{name}")
            tree(CORE, c, arms[name][0])
            tree(ZOO, z, arms[name][1])
        obs.setdefault("arms", {})[name] = [subprocess.run(["git", "-C", str(p), "rev-parse", "HEAD"], capture_output = True,
                                                           text = True).stdout.strip() for p in arms[name]]
    hf = Path(os.environ["HF_HOME"]) if args.small else work / "hf"
    cells = args.cells.split(",")
    models = dict(MODELS)
    if args.small:
        models.update({k: "trl-internal-testing/tiny-Qwen3ForCausalLM" for k in ("sft4", "sft16", "packed", "grpo")})
    env0 = {k: v for k, v in os.environ.items()
            if k not in ("PYTHONPATH", "PYTHONHOME", "AMD_CI_AUDIT_DIR", "AMD_CI_AUDIT_PACKAGES", "AMD_CI_AUDIT_SITE",
                         "GITHUB_TOKEN") and (not k.startswith("UNSLOTH_") or args.small)}
    env0.update(HF_HOME = str(hf), PYTHONUTF8 = "1", TOKENIZERS_PARALLELISM = "false", HF_HUB_DISABLE_PROGRESS_BARS = "1")
    os.environ["HF_HOME"] = str(hf)
    for kv in filter(None, args.env.split(";")):
        k, v = kv.split("=", 1)
        env0[k] = v
    dl = [m for m in {models[c] for c in cells} if m != "built"]
    code = ("import sys,datasets\nfrom huggingface_hub import snapshot_download\n"
            "for m in sys.argv[1:]: snapshot_download(m, ignore_patterns = ['*.pth', 'original/*', '*.gguf'])\n"
            "datasets.load_dataset('openai/gsm8k', 'main')\n")
    for i in range(4):
        if subprocess.run([args.python, "-c", code, *dl], env = env0).returncode == 0:
            break
        time.sleep(30)
    if "moe" in cells:
        models["moe"] = str(work / "moe_model")
        build_moe(work / "moe_model", args.small)
    logs = d / "runs"
    logs.mkdir(exist_ok = True)

    def one(cell, arm, rnd, warm, home):
        core, zoo = arms[arm]
        tag = f"{cell}_r{rnd}{'w' if warm else 'c'}_{arm}"
        env = dict(env0)
        env["PYTHONPATH"] = os.pathsep.join([str(core), str(zoo)])
        env.update(HOME = str(home), USERPROFILE = str(home), LOCALAPPDATA = str(home / "AppData" / "Local"),
                   XDG_CACHE_HOME = str(home / ".cache"), TMPDIR = str(home / "tmp"), TEMP = str(home / "tmp"),
                   TMP = str(home / "tmp"))
        for p in (home / "tmp", home / "AppData" / "Local", home / ".cache"):
            p.mkdir(parents = True, exist_ok = True)
        merged = work / f"merged_{tag}"
        jobs = [(cell, ["--model", models[cell], "--steps", str(3 if args.small else STEPS[cell])])]
        if cell == "sft4":
            jobs[0][1].extend(["--merged", str(merged)])
            jobs.append(("reload", ["--merged", str(merged)]))
        cwd = home / "cwd"
        cwd.mkdir(exist_ok = True)
        for mode, extra in jobs:
            t = f"{tag}_{mode}" if mode != cell else tag
            js, lg = logs / f"{t}.json", logs / f"{t}.log"
            cmd = [args.python, "-u", str(HERE / "amdv_cell.py"), "--mode", mode, "--out", str(js), "--core", str(core),
                   "--zoo", str(zoo), *extra] + (["--allow-cpu"] if args.small else [])
            t0 = time.time()
            with open(lg, "wb") as fh:
                try:
                    rc = subprocess.run(cmd, env = env, cwd = str(cwd), stdout = fh, stderr = subprocess.STDOUT,
                                        timeout = 3000).returncode
                except subprocess.TimeoutExpired:
                    rc = "timeout"
            r = {"tag": t, "cell": mode, "arm": arm, "round": rnd, "warm": warm, "rc": rc, "wall_s": round(time.time() - t0, 1)}
            if js.is_file():
                r.update(json.loads(js.read_text(encoding = "utf-8")))
            obs["runs"].append(r)
            print(f"{t}: rc {rc} wall {r['wall_s']} s phases {r.get('phase_s')} step {r.get('median_step_s')} "
                  f"peak {r.get('peak_alloc_mb')} err {str(r.get('error'))[:300]}", flush = True)
            out.write_text(json.dumps(obs, indent = 1, default = str), encoding = "utf-8")
            shutil.rmtree(str(js) + "_trainer", ignore_errors = True)
        shutil.rmtree(merged, ignore_errors = True)

    for rnd in range(args.rounds):
        for cell in cells:
            homes = {n: work / f"h{cell[:4]}{rnd}{i}" for i, n in enumerate(arms)}
            for warm in ((False,) if args.cold_only else (False, True)):
                if time.time() > t_end:
                    obs.setdefault("skipped", []).append(f"{cell} round {rnd} warm {warm}: time budget")
                    continue
                for arm in arms if rnd % 2 == 0 else reversed(list(arms)):
                    one(cell, arm, rnd, warm, homes[arm])
            for h in homes.values():
                shutil.rmtree(h, ignore_errors = True)
    out.write_text(json.dumps(obs, indent = 1, default = str), encoding = "utf-8")
    if not args.small:
        shutil.rmtree(work, ignore_errors = True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
