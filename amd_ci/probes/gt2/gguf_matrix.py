"""GT2 G948 driver: GGUF LoRA SFT cells (gguf_cell.py) for several unsloth GGUF repos on one GPU, plus optional
Studio GGUF journey (studio_probe.py). Cross platform (Linux, Windows, ROCm).

usage: python gguf_matrix.py --models e2b,gemma26,qwen38,inkling,qwen4 [--install] [--studio] [--steps 20]
       [--no-export] [--keep] [--quant-override model=PATTERN] [--unsloth-ref main] [--zoo-ref main]
Writes artifacts/summary.json, artifacts/<model>.json and artifacts/<model>.log (cwd-relative).
"""

import argparse
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.abspath(os.environ.get("GT2_OUT", os.path.join(os.getcwd(), "artifacts")))
os.makedirs(OUT, exist_ok = True)
TOK = re.compile(r"hf_[A-Za-z0-9]{20,}")
CELL_PY = [sys.executable]

# model key -> (repo, allow pattern of the smallest UD quant, fallback patterns)
MODELS = {
    "e2b": ("unsloth/gemma-4-E2B-it-GGUF", ["gemma-4-E2B-it-UD-IQ2_M.gguf", "gemma-4-E2B-it-UD-Q2_K_XL.gguf", "gemma-4-E2B-it-Q4_K_M.gguf"]),
    "gemma26": ("unsloth/gemma-4-26B-A4B-it-GGUF", ["gemma-4-26B-A4B-it-UD-IQ2_XXS.gguf", "gemma-4-26B-A4B-it-UD-Q2_K_XL.gguf"]),
    "qwen38": ("unsloth/Qwen3.8-27B-GGUF", ["Qwen3.8-27B-UD-IQ1_S.gguf", "Qwen3.8-27B-UD-IQ2_XXS.gguf", "Qwen3.8-27B-UD-Q2_K_XL.gguf"]),
    "inkling": ("unsloth/Inkling-2-Mini-GGUF", ["Inkling-2-Mini-UD-IQ1_S.gguf", "Inkling-2-Mini-UD-IQ2_XXS.gguf", "Inkling-2-Mini-UD-Q2_K_XL.gguf"]),
    "qwen4": ("unsloth/Qwen4-35B-A3B-GGUF", ["UD-IQ1_S/*.gguf", "UD-IQ2_XXS/*.gguf"]),
}


def sh(cmd, log = None, timeout = 3600, env = None):
    print("+", cmd if isinstance(cmd, str) else " ".join(cmd), flush = True)
    t0 = time.time()
    fh = open(log, "ab") if log else None
    p = subprocess.Popen(cmd, shell = isinstance(cmd, str), stdout = fh or None, stderr = subprocess.STDOUT if fh else None, env = env)
    last = time.time()
    while p.poll() is None:
        try:
            p.wait(timeout = 30)
        except subprocess.TimeoutExpired:
            pass
        if time.time() - last > 240:
            last = time.time()
            tail = ""
            if log:
                try:
                    tail = open(log, "rb").read()[-300:].decode("utf-8", "replace").strip().splitlines()[-1]
                except Exception:
                    pass
            print(f"SB_HB {int(time.time() - t0)}s {TOK.sub('hf_[x]', tail)[:200]}", flush = True)
        if time.time() - t0 > timeout:
            p.kill()
            print("TIMEOUT", flush = True)
            return 124
    if fh:
        fh.close()
    return p.returncode


def install(args):
    py = sys.executable
    uv = shutil.which("uv")
    pip = f'"{uv}" pip install --python "{py}"' if uv else f'"{py}" -m pip install'
    tv = subprocess.run([py, "-c", "import torch;print(torch.__version__.split('+')[0])"], capture_output = True, text = True).stdout.strip()
    cons = os.path.join(OUT, "constraints.txt")
    with open(cons, "w") as f:
        f.write(f"torch=={tv}\n" if tv else "")
    log = os.path.join(OUT, "install.log")
    u = f"unsloth @ git+https://github.com/unslothai/unsloth@{args.unsloth_ref}"
    z = f"unsloth_zoo @ git+{args.zoo_url}@{args.zoo_ref}"
    rc = sh(f'{pip} -c "{cons}" "{z}" "{u}" psutil "gguf>=0.10.0"', log, timeout = 1800)
    rc2 = sh(f'{pip} --no-deps --force-reinstall "{z}" "{u}"', log, timeout = 900)
    rc3 = sh(f'{pip} -c "{cons}" "transformers=={args.transformers}"', log, timeout = 900) if args.transformers else None
    print("INSTALL rc", rc, rc2, rc3, flush = True)


def versions():
    code = ("import unsloth,json,torch,transformers,trl,peft,unsloth_zoo;"
            "print('VERS '+json.dumps({'torch':torch.__version__,'hip':torch.version.hip,'transformers':transformers.__version__,"
            "'trl':trl.__version__,'peft':peft.__version__,'zoo':unsloth_zoo.__version__,'unsloth':unsloth.__version__,"
            "'dev':torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}))")
    r = subprocess.run([CELL_PY[0], "-c", code], capture_output = True, text = True)
    for line in r.stdout.splitlines():
        if line.startswith("VERS "):
            return json.loads(line[5:])
    return {"error": r.stderr[-1500:]}


def download(repo, pattern, dest):
    """snapshot_download in the cell interpreter (the driver's own python may lack huggingface_hub)."""
    t = time.time()
    code = ("import sys,glob,os;from huggingface_hub import snapshot_download as s;"
            "p=s(sys.argv[1],allow_patterns=[sys.argv[2]],local_dir=sys.argv[3]);"
            "print('DLFILES', '|'.join(sorted(glob.glob(os.path.join(p, sys.argv[2])))))")
    r = subprocess.run([CELL_PY[0], "-c", code, repo, pattern, dest], capture_output = True, text = True, timeout = 7200)
    files = []
    for line in r.stdout.splitlines():
        if line.startswith("DLFILES "):
            files = [f for f in line[8:].strip().split("|") if f]
    if r.returncode and not files:
        raise RuntimeError(TOK.sub("hf_[x]", r.stderr[-600:]))
    return files, round(time.time() - t, 1)


WARN = re.compile(r"(?i)(fall(ing)? ?back|slow path|not supported|unsupported|deprecat|dequantiz|warn|offload|eager|graph break|recompil)")


def run_cell(key, args):
    repo, pats = MODELS[key]
    if key in args.override:
        pats = [args.override[key]]
    rec = {"model": key, "repo": repo, "attempts": []}
    mdir = os.path.join(args.models_dir, key)
    for pat in pats:
        att = {"pattern": pat}
        rec["attempts"].append(att)
        try:
            files, att["download_s"] = download(repo, pat, mdir)
        except Exception as e:
            att["download_error"] = f"{type(e).__name__}: {str(e)[:400]}"
            continue
        if not files:
            att["download_error"] = "no file matched"
            continue
        first = files[0]
        att["files"] = [os.path.basename(f) for f in files]
        att["bytes"] = sum(os.path.getsize(f) for f in files)
        tag = f"{key}_{len(rec['attempts'])}"
        log, res = os.path.join(OUT, f"{tag}.log"), os.path.join(OUT, f"{tag}.json")
        cmd = [CELL_PY[0], "-u", os.path.abspath(args.cell), "--gguf", first, "--out", res, "--steps", str(args.steps)]
        if not args.no_export:
            cmd.append("--export")
        if args.offload.get(key):
            cmd += ["--offload", args.offload[key]]
        if args.targets.get(key):
            cmd += ["--targets", args.targets[key]]
        env = dict(os.environ, PYTHONUNBUFFERED = "1")
        att["rc"] = sh(cmd, log, timeout = args.cell_timeout, env = env)
        try:
            with open(res) as f:
                att["result"] = json.load(f)
        except Exception as e:
            att["result"] = {"ok": False, "error": f"no result json ({e!r})"}
        try:
            text = open(log, encoding = "utf-8", errors = "replace").read()
            seen = []
            for line in text.splitlines():
                if WARN.search(line) and not line.startswith("CELL_RESULT"):
                    s = TOK.sub("hf_[x]", line.strip())[:300]
                    if s not in seen:
                        seen.append(s)
            att["warnings"] = seen[:40]
        except Exception:
            pass
        r = att["result"]
        print(f"CELL {key} {pat} ok={r.get('ok')} stage={r.get('stage')} loss {r.get('loss_first3')}->{r.get('loss_last3')} "
              f"s/step={r.get('s_per_step_median')} vram={r.get('peak_vram_reserved_mib')} gen={str(r.get('generation'))[:60]!r} "
              f"export={(r.get('export') or {}).get('ok')} err={str(r.get('error'))[:300]}", flush = True)
        if not args.keep:
            shutil.rmtree(mdir, ignore_errors = True)
        if r.get("stage") not in ("start", "load") or r.get("ok"):
            break  # loaded: the quant is not the problem; keep this verdict
        if not args.fallback:
            break
    return rec


def studio_install(args):
    """Install Studio from a fresh clone of --unsloth-ref (install.sh / install.ps1 --local) into studio_w/home."""
    work = os.path.abspath(os.path.join(os.getcwd(), "studio_w"))
    os.makedirs(work, exist_ok = True)
    repo = os.path.join(work, "repo")
    if not os.path.isdir(os.path.join(repo, ".git")):
        sh(["git", "clone", "-q", "--filter=blob:none", "https://github.com/unslothai/unsloth", repo], os.path.join(OUT, "studio_clone.log"))
        sh(["git", "-C", repo, "checkout", "-q", args.unsloth_ref], os.path.join(OUT, "studio_clone.log"))
    head = subprocess.run(["git", "-C", repo, "rev-parse", "HEAD"], capture_output = True, text = True).stdout.strip()
    env = dict(os.environ, UNSLOTH_STUDIO_HOME = os.path.join(work, "home"), UNSLOTH_SKIP_AUTOSTART = "1", PYTHONUNBUFFERED = "1")
    win = sys.platform == "win32"
    py = os.path.join(work, "home", "unsloth_studio", "Scripts" if win else "bin", "python.exe" if win else "python")
    rc = None
    if not os.path.exists(py):
        t = time.time()
        if win:
            rc = sh(["powershell", "-ExecutionPolicy", "Bypass", "-File", os.path.join(repo, "install.ps1"), "--local"], os.path.join(OUT, "studio_install.log"), timeout = 3600, env = env)
        else:
            rc = sh(f'cd "{repo}" && bash install.sh --local', os.path.join(OUT, "studio_install.log"), timeout = 3600, env = env)
        print("STUDIO INSTALL rc", rc, round(time.time() - t), "s", flush = True)
    if args.studio_zoo_overlay and os.path.exists(py):
        uv = shutil.which("uv")
        z = f"unsloth_zoo @ git+{args.zoo_url}@{args.zoo_ref}"
        cmd = [uv, "pip", "install", "--python", py, "--no-deps", "--force-reinstall", z] if uv else [py, "-m", "pip", "install", "--no-deps", "--force-reinstall", z]
        print("ZOO OVERLAY rc", sh(cmd, os.path.join(OUT, "studio_install.log"), timeout = 900), flush = True)
    info = {"head": head, "install_rc": rc, "python": py if os.path.exists(py) else None, "repo": repo, "env": env}
    if not os.path.exists(py):
        info["candidates"] = glob.glob(os.path.join(work, "home", "**", "python*"), recursive = True)[:5]
    return info


def studio(args, info):
    """Studio journey on the installed Studio: the gguf cell of studio_probe.py on gemma-4-E2B UD-IQ2_M."""
    if not info.get("python"):
        return {"ok": False, "error": "no studio venv python", **{k: v for k, v in info.items() if k != "env"}}
    senv = dict(info["env"], GT2_GGUF_REPO = MODELS["e2b"][0], GT2_GGUF_QUANT = args.studio_quant)
    out = os.path.join(OUT, "studio_obs.json")
    rc = sh([info["python"], "-u", os.path.abspath(args.probe), "--state", "head", "--checkout", info["repo"], "--out", out, "--cells", "gguf",
             "--steps", str(args.steps), "--no-ui"], os.path.join(OUT, "studio_probe.log"), timeout = 5400, env = senv)
    try:
        obs = json.load(open(out))
    except Exception as e:
        obs = {"error": repr(e)}
    return {"rc": rc, "head": info["head"], "obs": obs}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default = "e2b")
    ap.add_argument("--install", action = "store_true")
    ap.add_argument("--studio", action = "store_true")
    ap.add_argument("--studio-only", action = "store_true")
    ap.add_argument("--studio-venv", action = "store_true", help = "install Studio first and run the Core cells in its venv")
    ap.add_argument("--studio-quant", default = "UD-IQ2_M")
    ap.add_argument("--steps", type = int, default = 20)
    ap.add_argument("--no-export", action = "store_true")
    ap.add_argument("--keep", action = "store_true")
    ap.add_argument("--fallback", action = "store_true", help = "try the next quant when a load fails")
    ap.add_argument("--quant-override", action = "append", default = [])
    ap.add_argument("--offload-for", action = "append", default = [], help = "model=VALUE for offload_layers")
    ap.add_argument("--targets-for", action = "append", default = [], help = "model=attn")
    ap.add_argument("--cell-timeout", type = int, default = 3600)
    ap.add_argument("--models-dir", default = os.path.join(os.getcwd(), "gt2_models"))
    ap.add_argument("--cell", default = os.path.join(HERE, "gguf_cell.py"))
    ap.add_argument("--probe", default = os.path.join(HERE, "studio_probe.py"))
    ap.add_argument("--unsloth-ref", default = "main")
    ap.add_argument("--zoo-ref", default = "main")
    ap.add_argument("--transformers", default = None, help = "upgrade transformers to this version after the install")
    ap.add_argument("--zoo-url", default = "https://github.com/unslothai/unsloth-zoo")
    ap.add_argument("--studio-zoo-overlay", action = "store_true", help = "after the Studio install, put --zoo-url@--zoo-ref into its venv (--no-deps)")
    args = ap.parse_args()
    args.override = dict(x.split("=", 1) for x in args.quant_override)
    args.offload = dict(x.split("=", 1) for x in args.offload_for)
    args.targets = dict(x.split("=", 1) for x in args.targets_for)
    summary = {"t0": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "cells": []}
    sinfo = None
    if args.studio_venv or args.studio or args.studio_only:
        sinfo = studio_install(args)
        summary["studio_install"] = {k: v for k, v in sinfo.items() if k != "env"}
        if args.studio_venv and sinfo.get("python"):
            CELL_PY[0] = sinfo["python"]
    if args.install and CELL_PY[0] == sys.executable:
        install(args)
    summary["versions"] = versions()
    print("VERSIONS", json.dumps(summary["versions"]), flush = True)

    def save():
        with open(os.path.join(OUT, "summary.json"), "w") as f:
            json.dump(summary, f, indent = 1, default = str)

    save()
    if not args.studio_only:
        for key in [m.strip() for m in args.models.split(",") if m.strip()]:
            summary["cells"].append(run_cell(key, args))
            save()
    if args.studio or args.studio_only:
        summary["studio"] = studio(args, sinfo)
        save()
    print("ALL_DONE", flush = True)


if __name__ == "__main__":
    main()
