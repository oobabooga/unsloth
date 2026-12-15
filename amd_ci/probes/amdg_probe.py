#!/usr/bin/env python3
"""AMDG probe (one unsloth-zoo state). Observes only; JSON via --out.

1. ROCm build identity of the job's torch, and of extra wheels in their own venvs (--extra-venv name|index|spec,
   built once and reused by the next state): torch.version.hip, torch.__version__, device, Unsloth's own answers.
2. unsloth_zoo gate decisions (this state's checkout): real wheel, then torch.version.hip forced to None (a build
   that carries ROCm only in its +rocm tag), each with the real arch and with gfx1201 reported (RDNA4 K-tail gate).
3. unsloth (core) gate decisions: core at --core-sha (base state) or --core-sha + patches/amdg_core.patch (head
   state), real and hip=None.
4. --tunable: UNSLOTH_ROCM_TUNABLEOP=1 through prepare_model_for_training on tiny Qwen2.5-VL (text-only batches)
   and tiny Qwen3, in the venv named by --tunable-venv (torch >= 2.15).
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
PYPI = "https://pypi.org/simple"
# Extra wheels, by name: (index, requirement specs).
PRESETS = {
    "pt215": ("https://download.pytorch.org/whl/rocm7.14", "torch==2.15.0+rocm7.14"),
    "therock": ("https://rocm.nightlies.amd.com/whl-multi-arch/", "torch[device-gfx1151]"),
    "amd_gfx1151": ("https://repo.amd.com/rocm/whl/gfx1151/", "torch"),
    "amd_multiarch": ("https://repo.amd.com/rocm/whl-multi-arch/", "torch[device-gfx1151]==2.11.0+rocm7.14.0"),
}
WIN = os.name == "nt"
STACK = ["accelerate", "sentencepiece>=0.2.0", "protobuf", "huggingface_hub>=0.34.0", "einops", "psutil", "tqdm",
         "regex", "pillow", "packaging", "numpy", "requests", "filelock", "typing_extensions", "pydantic", "pyyaml",
         "msgspec", "torchao", "hf_transfer", "wheel", "certifi", "datasets>=3.4.1,!=4.0.*,!=4.1.0,!=4.4.*,!=4.5.0,<5.0.0"]


def sh(cmd, log: Path, timeout = 3600, env = None, cwd = None):
    with open(log, "ab") as fh:
        fh.write(("\n$ " + " ".join(map(str, cmd)) + "\n").encode("utf-8"))
        fh.flush()
        try:
            return subprocess.run(cmd, stdout = fh, stderr = subprocess.STDOUT, timeout = timeout, env = env,
                                  cwd = cwd).returncode
        except subprocess.TimeoutExpired:
            return "timeout"
        except FileNotFoundError as e:
            fh.write(f"{e!r}\n".encode("utf-8"))
            return "not_found"


def tail(p: Path, n = 3000):
    return p.read_text(encoding = "utf-8", errors = "replace")[-n:] if p.is_file() else ""


def load(p: Path):
    try:
        return json.loads(p.read_text(encoding = "utf-8"))
    except Exception as e:  # noqa: BLE001
        return {"parse_error": repr(e)}


def venv_python(venv: Path) -> str:
    return str(venv / ("Scripts/python.exe" if WIN else "bin/python"))


_UV = []


def find_uv(log: Path):
    """uv (pip cannot resolve the ROCm torch index against PyPI): on PATH, else installed into the job venv."""
    if not _UV:
        uv = shutil.which("uv")
        if not uv:
            sh([sys.executable, "-m", "pip", "install", "-q", "uv"], log, timeout = 600)
            cand = Path(sys.executable).parent / ("uv.exe" if WIN else "uv")
            uv = str(cand) if cand.is_file() else None
        _UV.append(uv)
    return _UV[0]


def pip_cmd(py: str):
    uv = _UV[0] if _UV else shutil.which("uv")
    if uv:
        return [uv, "pip", "install", "--python", py, "--index-strategy", "unsafe-best-match"]
    return [py, "-m", "pip", "install", "-q", "--disable-pip-version-check"]


def build_venv(venv: Path, index: str, spec: str, log: Path, stack: bool) -> dict:
    info: dict = {"venv": str(venv), "index": index, "spec": spec}
    marker = venv / ".amdg_ready"
    if marker.is_file():
        info["reused"] = True
        return info
    py = venv_python(venv)
    uv = find_uv(log)
    steps = [("venv", [uv, "venv", "-q", "--clear", "--seed", "--python", sys.executable, str(venv)] if uv else
              [sys.executable, "-m", "venv", str(venv)]),
             ("torch", pip_cmd(py) + ["--pre", "--index-url", index, "--extra-index-url", PYPI, *spec.split()])]
    if stack:
        steps.append(("stack", pip_cmd(py) + ["--extra-index-url", PYPI, "transformers==5.18.0", "peft==0.21.3", "trl==1.18.0",
                                              *STACK]))
    info["steps"] = {}
    # The job's constraints file pins the job venv's torch; this venv carries its own.
    env = {k: v for k, v in os.environ.items() if k not in ("PIP_CONSTRAINT", "UV_CONSTRAINT")}
    for name, cmd in steps:
        rc = sh(cmd, log, timeout = 3000, env = env)
        info["steps"][name] = rc
        if rc != 0:
            info["error"] = f"step {name} rc={rc}"
            info["log_tail"] = tail(log)
            return info
    marker.write_text("ok", encoding = "utf-8")
    return info


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True)
    ap.add_argument("--out", required = True, type = Path)
    ap.add_argument("--python", default = sys.executable)
    ap.add_argument("--core-sha", required = True)
    ap.add_argument("--core-repo", default = "https://github.com/unslothai/unsloth")
    ap.add_argument("--extra-venv", action = "append", default = [], help = "a PRESETS name")
    ap.add_argument("--tunable", action = "store_true")
    ap.add_argument("--tunable-venv", default = "")
    args = ap.parse_args()
    args.out = args.out.resolve()
    out_dir = args.out.parent / f"amdg_{args.state}"
    out_dir.mkdir(parents = True, exist_ok = True)
    work = Path(os.environ.get("AMD_CI_WORK") or args.out.parent.parent.parent)
    scratch = work / "amdg_scratch"
    scratch.mkdir(parents = True, exist_ok = True)
    obs: dict = {"state": args.state, "checkout": args.checkout, "platform": sys.platform,
                 "args": {k: str(v) for k, v in vars(args).items()}}

    def dump():
        args.out.write_text(json.dumps(obs, indent = 2, default = str), encoding = "utf-8")

    obs["git_head"] = subprocess.run(["git", "rev-parse", "HEAD"], cwd = args.checkout, capture_output = True,
                                     text = True, encoding = "utf-8").stdout.strip()
    base_env = dict(os.environ)
    base_env.update({"PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1", "UNSLOTH_IS_PRESENT": "1",
                     "UNSLOTH_DISABLE_AUTO_UPDATES": "1", "HF_HUB_DISABLE_TELEMETRY": "1",
                     "TOKENIZERS_PARALLELISM": "false"})
    for k in [k for k in base_env if k.startswith("PYTORCH_TUNABLEOP_") or k in ("UNSLOTH_ROCM_GEMM_KTAIL_PAD",)]:
        base_env.pop(k)
    pp = base_env.get("PYTHONPATH", "")

    def env_with(front: list[str], extra: dict | None = None) -> dict:
        e = dict(base_env)
        e["PYTHONPATH"] = os.pathsep.join(front + ([pp] if pp else []))
        e.update(extra or {})
        return e

    def child(tag, py, script, cargs, env, timeout = 900):
        o, lg = out_dir / f"{tag}.json", out_dir / f"{tag}.log"
        if o.exists():
            o.unlink()
        t0 = time.time()
        rc = sh([py, "-u", str(HERE / script), *cargs, "--out", str(o)], lg, timeout = timeout, env = env,
                cwd = str(out_dir))
        r = load(o) if o.is_file() else {"missing_output": True}
        r["rc"], r["wall_s"] = rc, round(time.time() - t0, 1)
        if rc != 0 or r.get("missing_output") or r.get("error") or r.get("errors"):
            r["log_tail"] = tail(lg, 2500)
        return r

    # 1 + 2: zoo gates in the job's venv (the zoo profile's ROCm torch).
    zenv = env_with([args.checkout])
    obs["zoo"] = {}
    for sim in ("none", "sdk"):
        for arch in ("", "gfx1201"):
            tag = f"zoo_{sim}_{arch or 'real'}"
            cargs = ["--which", "zoo", "--sim", sim] + (["--fake-arch", arch] if arch else [])
            obs["zoo"][tag] = child(tag, args.python, "amdg_gates.py", cargs, zenv)
            dump()

    # 3: core gates.
    core_base = scratch / "core_base"
    log = out_dir / "core_setup.log"
    if not (core_base / ".git").exists():
        obs["core_clone"] = [sh(["git", "clone", "-q", "--filter=blob:none", "--no-checkout", args.core_repo,
                                 str(core_base)], log, timeout = 1200),
                             sh(["git", "-c", "core.autocrlf=false", "checkout", "-q", "--detach", args.core_sha],
                                log, cwd = str(core_base), timeout = 1200)]
    core = core_base
    if args.state != "base":
        core = scratch / "core_head"
        if not (core / ".amdg_patched").is_file():
            if core.exists():
                shutil.rmtree(core, ignore_errors = True)
            rcs = [sh(["git", "clone", "-q", "--no-checkout", str(core_base), str(core)], log),
                   sh(["git", "-c", "core.autocrlf=false", "checkout", "-q", "--detach", args.core_sha], log,
                      cwd = str(core))]
            patch = HERE.parent / "patches" / "amdg_core.patch"
            rcs.append(sh(["git", "apply", "--ignore-whitespace", str(patch)], log, cwd = str(core)))
            obs["core_patch_rcs"] = rcs
            if all(r == 0 for r in rcs):
                (core / ".amdg_patched").write_text("ok", encoding = "utf-8")
    obs["core_dir"] = str(core)
    obs["core_head_sha"] = subprocess.run(["git", "rev-parse", "HEAD"], cwd = core, capture_output = True,
                                          text = True).stdout.strip()
    obs["core_diff_stat"] = subprocess.run(["git", "diff", "--shortstat"], cwd = core, capture_output = True,
                                           text = True).stdout.strip()
    obs["core_setup_log"] = tail(log, 1500)
    cenv = env_with([str(core), args.checkout])
    obs["core"] = {}
    for sim in ("none", "sdk"):
        tag = f"core_{sim}"
        obs["core"][tag] = child(tag, args.python, "amdg_gates.py", ["--which", "core", "--sim", sim], cenv, 1500)
        dump()

    # Extra wheels: identity (and the TunableOp venv).
    obs["extra"] = {}
    venvs = {}
    for item in args.extra_venv:
        name = item
        index, spec = PRESETS[name]
        v = scratch / f"venv_{name}"
        info = build_venv(v, index, spec, out_dir / f"venv_{name}.log", stack = (name == args.tunable_venv))
        venvs[name] = venv_python(v)
        rec = {"build": info}
        if not info.get("error"):
            # Identity plus Unsloth's own detection helpers on that wheel (loaded by file path).
            rec["identity"] = child(f"ident_{name}", venvs[name], "amdg_gates.py", ["--which", "identity"],
                                    env_with([args.checkout], {"AMDG_ZOO_DIR": args.checkout,
                                                               "AMDG_CORE_DIR": str(core)}))
        obs["extra"][name] = rec
        dump()

    # 4: TunableOp.
    if args.tunable:
        py = venvs.get(args.tunable_venv)
        obs["tunable"] = {}
        if not py:
            obs["tunable"]["error"] = f"no venv {args.tunable_venv!r}"
        else:
            hf = scratch / "hf"
            for kind, model in (("vlm", "trl-internal-testing/tiny-Qwen2_5_VLForConditionalGeneration"),
                                ("causal", "trl-internal-testing/tiny-Qwen3ForCausalLM")):
                home = scratch / f"home_{args.state}_{kind}"
                if home.exists():
                    shutil.rmtree(home, ignore_errors = True)
                home.mkdir(parents = True)
                # Core checkout after the zoo: unsloth_zoo only needs to find it (find_spec), never imports it here.
                e = env_with([args.checkout, str(core)], {"UNSLOTH_ROCM_TUNABLEOP": "1", "HOME": str(home),
                                               "USERPROFILE": str(home), "HF_HOME": str(hf)})
                obs["tunable"][kind] = child(f"tunable_{kind}", py, "amdg_tunable.py",
                                             ["--model", model, "--kind", kind, "--steps", "6"], e, 2400)
                dump()
    dump()
    return 0


if __name__ == "__main__":
    sys.exit(main())
