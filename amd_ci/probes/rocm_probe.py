#!/usr/bin/env python3
"""The same Unsloth finetunes on several ROCm builds of torch, one machine: checks, then training cells, arms in both
orders with one arm measured twice (A/A). Python packages other than the torch family are equal in all arms."""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from amdv_probe import CORE, HERE, ZOO, build_moe, tree  # noqa: E402

PT, AMD = "https://download.pytorch.org/whl/", "https://repo.amd.com/rocm/whl/"
ARMS = {  # name -> (torch, torchvision, index)
    "amd211": ("2.11.0+rocm7.13.0", "0.26.0+rocm7.13.0", AMD + "{family}/"),   # what install.sh gives Strix and RDNA 4 today
    "gen211": ("2.11.0+rocm7.2", "0.26.0+rocm7.2", PT + "rocm7.2"),            # what install.sh gives other AMD cards today
    "r72": ("2.14.1+rocm7.2", "0.29.1+rocm7.2", PT + "rocm7.2"),
    "r714": ("2.14.1+rocm7.14", "0.29.1+rocm7.14", PT + "rocm7.14"),
    "r715": ("2.15.0+rocm7.14", "0.29.2+rocm7.14", PT + "rocm7.14"),
    "r150": ("2.15.0+rocm10.0", "0.29.2+rocm10.0", PT + "rocm10.0"),
    "r102": ("2.16.0+rocm10.2", "0.29.2+rocm10.0", PT + "rocm10.2"),
}
CELLS = {  # mode -> (model, steps, extra)
    "sft4": ("unsloth/Qwen3-1.7B-unsloth-bnb-4bit", 30, ["--merged", "MERGED", "--gguf-out", "GGUF"]),
    "lora16": ("unsloth/Llama-3.2-1B-Instruct", 30, []),
    "gguf": ("unsloth/Llama-3.2-1B-Instruct-GGUF", 40, ["--gguf-file", "Llama-3.2-1B-Instruct-Q4_K_M.gguf"]),
    "sft16": ("unsloth/gemma-3-1b-it", 30, ["--gen"]),
    "flexlen": ("unsloth/gemma-3-1b-it", 10, ["--gen"]),   # flex for every row: static kernels against symbolic lengths
    "grpo": ("unsloth/Llama-3.2-1B-Instruct", 6, []),
    "moe": ("built", 40, []),
    "gem": ("unsloth/gemma-3-4b-it-unsloth-bnb-4bit", 12, ["--four-bit"]),
}
CHECKS = ["versions", "flex_dynamic", "unsloth_import"]
OLD_CHECKS = ["versions", "matmul", "sdpa_causal", "sdpa_masked", "sdpa_hd256", "grouped_mm", "compile_mlp", "flex_compile",
          "bnb", "triton_kernel", "unsloth_import"]
TESTS = []
OLD_TESTS = ["tests/test_int8_lora_rocm_gpu.py", "tests/test_gdn_rocm_fp32_gpu.py", "tests/test_fla_rocm_autotune.py"]
SKIP = re.compile(r"^(torch|torchvision|torchaudio|torchao|torchcodec|triton|triton-rocm|unsloth|unsloth[-_]zoo|rocm|rocm[-_].*|"
                  r"amdgpu.*|nvidia.*|xformers|vllm|flash[-_]attn.*|triton[-_]kernels)$", re.I)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", default = "head")
    ap.add_argument("--checkout", default = "")
    ap.add_argument("--out", required = True, type = Path)
    ap.add_argument("--python", default = sys.executable)
    ap.add_argument("--core-sha", required = True)
    ap.add_argument("--zoo-sha", required = True)
    ap.add_argument("--family", required = True, help = "gfx1151 or gfx120X-all: AMD's index of this card")
    ap.add_argument("--arms", required = True)
    ap.add_argument("--aa", default = "r72")
    ap.add_argument("--cells", default = "sft4,lora16,gguf,grpo,moe")
    ap.add_argument("--rounds", type = int, default = 1)
    ap.add_argument("--budget-min", type = float, default = 200)
    ap.add_argument("--dry", default = "", help = "coredir:zoodir, tiny models on this Python, no installs")
    a = ap.parse_args()
    out = a.out.resolve()
    d = out.parent
    d.mkdir(parents = True, exist_ok = True)
    obs = {"state": a.state, "install": {}, "checks": {}, "pytest": {}, "runs": []}
    save = lambda: out.write_text(json.dumps(obs, indent = 1, default = str), encoding = "utf-8")
    save()
    if a.state != "head":
        return 0
    t_end = time.time() + a.budget_min * 60
    work = Path(os.environ.get("AMD_CI_WORK") or d) / "rocm"
    work.mkdir(parents = True, exist_ok = True)
    logs = d / "runs"
    logs.mkdir(exist_ok = True)
    if a.dry:
        core, zoo = map(Path, a.dry.split(":"))
    else:
        core, zoo = work / "core", work / "zoo"
        tree(CORE, a.core_sha, core)
        tree(ZOO, a.zoo_sha, zoo)
    env0 = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME", "GITHUB_TOKEN", "HF_TOKEN", "PIP_CONSTRAINT",
            "UV_CONSTRAINT", "VIRTUAL_ENV") and not k.startswith("AMD_CI_AUDIT") and (a.dry or not k.startswith("UNSLOTH_"))}
    env0.update(PYTHONUTF8 = "1", TOKENIZERS_PARALLELISM = "false", HF_HUB_DISABLE_PROGRESS_BARS = "1",
                TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL = "1", UV_SKIP_WHEEL_FILENAME_CHECK = "1")
    if not a.dry:
        env0["HF_HOME"] = str(work / "hf")
    os.environ["HF_HOME"] = env0["HF_HOME"]
    names, pys = a.arms.split(","), {}
    if a.dry:
        pys = dict.fromkeys(names, a.python)
    else:
        # Studio's own pin: uv 0.14 and newer refuse AMD's rocm-sdk-core wheel (its script is named amdclang++).
        subprocess.run([a.python, "-m", "pip", "install", "-q", "--no-deps", "--target", str(work / "uv"), "uv==0.13.5"], check = True, env = env0)
        uv = str(work / "uv" / "bin" / "uv")
        # Exact versions of what the installer put into its environment, the bitsandbytes pre-release included.
        code = ("import importlib.metadata as m, json\nfor x in m.distributions():\n"
                "    u = x.read_text('direct_url.json'); u = json.loads(u).get('url') if u else None\n"
                "    print(json.dumps([x.metadata['Name'], x.version, u]))")
        have = [json.loads(x) for x in subprocess.run([a.python, "-c", code], capture_output = True, text = True).stdout.splitlines()]
        req = work / "req.txt"
        req.write_text("\n".join(sorted({f"{n} @ {u}" if u else f"{n}=={v}" for n, v, u in have
                                         if n and not SKIP.match(n) and not (u or "").startswith("file:")})), encoding = "utf-8")
        shutil.copy(req, d / "requirements_common.txt")
        for n in names:
            tv, vv, idx = ARMS[n]
            idx, v, t0 = idx.format(family = a.family), work / f"venv_{n}", time.time()
            py = str(v / "bin" / "python")
            fam = [f"torch=={tv}"] + ([f"torchvision=={vv}"] if vv else [])
            with open(logs / f"install_{n}.log", "wb") as fh:
                rcs = [subprocess.run(c, stdout = fh, stderr = subprocess.STDOUT, env = env0).returncode for c in (
                    [uv, "venv", "-q", "--python", a.python, str(v)],
                    [uv, "pip", "install", "--python", py, "--default-index", "https://pypi.org/simple", "--index", idx, *fam],
                    [uv, "pip", "install", "--python", py, "--no-deps", "-r", str(req)],
                    # The import guards ask for installed packages; the pinned trees on PYTHONPATH come first and the cells assert it.
                    [uv, "pip", "install", "--python", py, "--no-deps", "unsloth", "unsloth_zoo"],
                    [uv, "pip", "install", "--python", py, "pytest", "psutil"])]
            du = sum(f.stat().st_size for f in v.rglob("*") if f.is_file() and not f.is_symlink()) >> 20
            obs["install"][n] = {"rcs": rcs, "s": round(time.time() - t0), "mb": du, "index": idx}
            print("install", n, obs["install"][n], flush = True)
            save()
            v = subprocess.run([py, "-c", "import torch; print(torch.__version__, torch.version.hip)"], env = env0, capture_output = True, text = True)
            obs["install"][n]["torch"] = v.stdout.strip() or v.stderr[-300:]
            if not any(rcs) and v.stdout.startswith(tv + " ") and "None" not in v.stdout:
                pys[n] = py

        if len(pys) < 2:
            raise SystemExit("fewer than two environments installed: nothing to compare")

    def env_for(home):
        for p in (home / "tmp", home / ".cache", home / "cwd"):
            p.mkdir(parents = True, exist_ok = True)
        return dict(env0, PYTHONPATH = os.pathsep.join([str(core), str(zoo)]), HOME = str(home), XDG_CACHE_HOME = str(home / ".cache"),
                    TMPDIR = str(home / "tmp"))

    for n, py in pys.items():
        obs["checks"][n] = {}
        for c in CHECKS:
            js = logs / f"check_{n}_{c}.json"
            home = work / f"hc_{n}"
            with open(logs / f"check_{n}_{c}.log", "wb") as fh:
                try:
                    rc = subprocess.run([py, "-u", str(HERE / "rocm_check.py"), c, str(js)], env = env_for(home), cwd = str(home / "cwd"),
                                        stdout = fh, stderr = subprocess.STDOUT, timeout = 600).returncode
                except subprocess.TimeoutExpired:
                    rc = "timeout"
            obs["checks"][n][c] = dict(json.loads(js.read_text()) if js.is_file() else {}, rc = rc)
            print("check", n, c, str(obs["checks"][n][c])[:300], flush = True)
        save()
        if not obs["checks"][n]["unsloth_import"].get("ok"):
            raise SystemExit(f"{n}: unsloth does not import, the training cells would all be void")
        if TESTS and not a.dry:
            p = subprocess.run([py, "-m", "pytest", "-q", "-o", "addopts=", "-p", "no:cacheprovider", "-rfE", *[t for t in TESTS if (core / t).exists()]],
                               env = env_for(work / f"hc_{n}"), cwd = str(core), capture_output = True, text = True)
            (logs / f"pytest_{n}.log").write_text(p.stdout + p.stderr)
            obs["pytest"][n] = {"rc": p.returncode, "last": p.stdout.strip().splitlines()[-1:],
                                "failed": [x[:200] for x in p.stdout.splitlines() if x.startswith(("FAILED", "ERROR"))]}
            print("pytest", n, obs["pytest"][n]["last"], flush = True)
        save()
    cells = a.cells.split(",")
    first = next(iter(pys.values()))
    if a.dry:
        model = {c: "trl-internal-testing/tiny-Qwen3ForCausalLM" for c in cells}
    else:
        code = ("import sys\nfrom huggingface_hub import snapshot_download, hf_hub_download\nimport datasets\n"
                "datasets.load_dataset('openai/gsm8k', 'main')\n"
                "for m in sys.argv[1:]:\n    r, f = (m.split('|') + [''])[:2]\n"
                "    [hf_hub_download(r, f), snapshot_download(r, allow_patterns = ['*.json', '*.txt', '*.jinja'])] if f else "
                "snapshot_download(r, ignore_patterns = ['original/*', '*.pth', '*.gguf'])\n")
        dl = [CELLS[c][0] + (f"|{CELLS[c][2][1]}" if c == "gguf" else "") for c in cells if c != "moe"]
        subprocess.run([first, "-c", code, *dl], env = env0, check = True)
        model = {c: CELLS[c][0] for c in cells}
    if "moe" in cells:
        sys.executable = first
        build_moe(work / "moe_model", bool(a.dry))
        model["moe"] = str(work / "moe_model")

    def one(cell, arm, py, tag, more = {}):
        home = work / f"h_{cell}_{arm}"
        js, lg, t0 = logs / f"{tag}.json", logs / f"{tag}.log", time.time()
        extra = [str(home / x.lower()) if x in ("MERGED", "GGUF") else x for x in CELLS[cell][2] if not (a.dry and x == "--gen")]
        cmd = [py, "-u", str(HERE / "amdv_cell.py"), "--mode", "sft16" if cell == "flexlen" else cell, "--out", str(js), "--core", str(core), "--zoo", str(zoo),
               "--model", model[cell], "--steps", str(3 if a.dry else CELLS[cell][1]), *extra] + (["--allow-cpu"] if a.dry else [])
        if cell == "sft4":
            shutil.rmtree(home / "merged", ignore_errors = True)
        with open(lg, "wb") as fh:
            try:
                rc = subprocess.run(cmd, env = dict(env_for(home), **more), cwd = str(home / "cwd"), stdout = fh, stderr = subprocess.STDOUT, timeout = 1500).returncode
            except subprocess.TimeoutExpired:
                rc = "timeout"
        x = {"tag": tag, "cell": cell, "arm": arm, "rc": rc, "wall_s": round(time.time() - t0, 1)}
        if js.is_file():
            x.update(json.loads(js.read_text(encoding = "utf-8")))
        obs["runs"].append(x)
        save()
        shutil.rmtree(str(js) + "_trainer", ignore_errors = True)
        print(tag, "rc", rc, x["wall_s"], "med", x.get("median_step_s"), "peak", x.get("peak_alloc_mb"), "loss", (x.get("loss") or [None])[-1],
              "tok/s", (x.get("rollout_tok_s") or [None])[-1], str(x.get("error"))[:200], flush = True)

    # Short rows train on SDPA by default: switched off here, or these runs would hardly touch flex. Own HOME each: cold caches.
    VAR = {"stat": {"UNSLOTH_ROCM_SHORT_ROW_SDPA": "0"}, "dyn": {"UNSLOTH_ROCM_SHORT_ROW_SDPA": "0", "UNSLOTH_ROCM_FLEX_STATIC": "0"}}
    if "flexlen" in cells:
        cells.remove("flexlen")
        for n, py in pys.items():
            for v in ("dyn", "stat"):
                if time.time() > t_end:
                    obs.setdefault("skipped", []).append(f"flexlen {n}{v}: time budget")
                    continue
                one("flexlen", n + v, py, f"flexlen_{n}{v}", VAR[v])
    order = list(pys)
    for cell in cells:
        for rnd in range((a.rounds if cell == "sft16" else 0) + 1):   # round 0 fills each arm's caches and is not compared
            seq = [(n, "") for n in order] + ([(a.aa, "aa")] if a.aa in pys and rnd else [])
            for n, x in (seq if rnd % 2 else seq[::-1]):
                if time.time() > t_end:
                    obs.setdefault("skipped", []).append(f"{cell} round {rnd} {n}{x}: time budget")
                    continue
                one(cell, n, pys[n], f"{cell}_{rnd}_{n}{x}")
    if "sft4" in cells:
        for n, py in pys.items():
            if (work / f"h_sft4_{n}" / "merged").is_dir():
                js, lg, home = logs / f"reload_{n}.json", logs / f"reload_{n}.log", work / f"h_sft4_{n}"
                with open(lg, "wb") as fh:
                    rc = subprocess.run([py, "-u", str(HERE / "amdv_cell.py"), "--mode", "reload", "--merged", str(home / "merged"), "--out", str(js),
                                         "--core", str(core), "--zoo", str(zoo)] + (["--allow-cpu"] if a.dry else []), env = env_for(home), cwd = str(home / "cwd"),
                                        stdout = fh, stderr = subprocess.STDOUT, timeout = 1500).returncode
                obs["runs"].append(dict(json.loads(js.read_text()) if js.is_file() else {}, tag = f"reload_{n}", cell = "reload", arm = n, rc = rc))
                print(obs["runs"][-1]["tag"], rc, flush = True)
                # the exported q8_0 file: once with Unsloth's own loader, once with the llama.cpp the export installed
                g = next((f for q in ("gguf_gguf", "gguf") for f in sorted((home / q).glob("*Q8_0*.gguf"))), None)
                js, lg = logs / f"ggufload_{n}.json", logs / f"ggufload_{n}.log"
                x = {"tag": f"ggufload_{n}", "cell": "ggufload", "arm": n, "rc": None, "file": str(g)}
                if g is not None:
                    with open(lg, "wb") as fh:
                        x["rc"] = subprocess.run([py, "-u", str(HERE / "amdv_cell.py"), "--mode", "reload", "--merged", str(g.parent), "--gguf-file", g.name,
                                                  "--out", str(js), "--core", str(core), "--zoo", str(zoo)] + (["--allow-cpu"] if a.dry else []),
                                                 env = env_for(home), cwd = str(home / "cwd"), stdout = fh, stderr = subprocess.STDOUT, timeout = 900).returncode
                    if js.is_file():
                        x.update(json.loads(js.read_text()))
                    b = next((b for nm in ("llama-completion", "llama-cli") for b in (home / ".unsloth" / "llama.cpp").rglob(nm) if b.is_file()), None)
                    x["bin"] = str(b)
                    if b is not None:
                        (logs / "prompt.txt").write_text(obs["runs"][-1].get("prompt_text") or "The capital of France is", encoding = "utf-8")
                        c = [str(b), "-m", str(g), "-f", str(logs / "prompt.txt"), "-n", "64", "--temp", "0", "-ngl", "0", "-t", "8", "--no-display-prompt"]
                        c += ["-no-cnv"] if b.name == "llama-completion" else ["--single-turn"]
                        try:
                            q = subprocess.run(c, env = env_for(home), cwd = str(home / "cwd"), stdin = subprocess.DEVNULL, capture_output = True, timeout = 600)
                            x["llama"] = {"rc": q.returncode, "out": q.stdout.decode("utf-8", "replace")[-1500:], "err": q.stderr.decode("utf-8", "replace")[-600:]}
                        except subprocess.TimeoutExpired:
                            x["llama"] = {"rc": "timeout"}
                obs["runs"].append(x)
                print(x["tag"], x["rc"], repr(x.get("gen_text"))[:200], str(x.get("llama"))[:400], flush = True)
    save()
    if not a.dry:
        shutil.rmtree(work, ignore_errors = True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
