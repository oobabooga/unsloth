#!/usr/bin/env python3
"""AL1 (2026-12-06): UNSLOTH_ROCM_TUNABLEOP=1 off vs on on current main (zbase = flag off, zhead = flag on; cold = tunes, cached = table reused). Derived from FM1926-02 (gfx1151 Linux): torch 2.15 TunableOp wildcard fallback for variable token counts vs the current default
(hipBLASLt, TunableOp off) for Core bf16 LoRA training. A measurement inside the head state only (unsloth main, zoo
--zoo-sha); base recorded and skipped. Per model, fresh processes, same seed / data:
  tune     one process, tuning on inside dynamic_dims_mask(M, K), seed steps at --seed-len; torch writes raw0.csv
  tables   exact (concrete rows), native (as written, incl. the '*' rows torch made), synth (concrete + every
           concrete row with the seed token count replaced by '*')
  engage   one step at an unseen length per wildcard table, PYTORCH_TUNABLEOP_VERBOSE=3 to a file (counts only)
  time     interleaved arms over the same variable-length list, plus exact@seed / default@seed at the seed length
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import shutil
import stat
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PYPI = "https://pypi.org/simple"
STACK = ["accelerate", "datasets>=4.7.0", "sentencepiece>=0.2.0", "protobuf",
         "huggingface_hub>=0.34.0", "bitsandbytes", "einops", "msgspec", "psutil", "tqdm", "regex", "pillow",
         "packaging", "numpy", "wheel", "requests", "filelock", "typing_extensions", "typer>=0.19.0,<0.29", "rich",
         "pydantic", "pyyaml", "json5>=0.9.25", "nest-asyncio", "structlog>=24.1.0", "click>=8.0", "tyro",
         "diffusers", "certifi"]
CLEAR = ("UNSLOTH_COMPILE_DISABLE", "UNSLOTH_MOE_BACKEND", "UNSLOTH_FORCE_FLOAT32", "TORCHDYNAMO_DISABLE",
         "TORCH_BLAS_PREFER_HIPBLASLT", "TORCH_BLAS_PREFER_CUBLASLT", "DISABLE_ADDMM_HIP_LT", "UNSLOTH_ROCM_PREFER_ROCBLAS",
         "HIPBLASLT_WORKSPACE_SIZE", "CUBLASLT_WORKSPACE_SIZE")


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


def pip_cmd(py: str):
    uv = shutil.which("uv")
    if uv:
        return [uv, "pip", "install", "--python", py, "--index-strategy", "unsafe-best-match"]
    return [py, "-m", "pip", "install", "-q", "--disable-pip-version-check"]


def sha(p: Path):
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None


def load(p: Path):
    try:
        return json.loads(p.read_text(encoding = "utf-8"))
    except Exception as e:  # noqa: BLE001
        return {"parse_error": repr(e)}


def build_tables(raw: Path, ms: Path, seed_len: int):
    lines = raw.read_text(encoding = "utf-8").splitlines()
    head = [ln for ln in lines if ln.startswith("Validator")]
    rows = [ln for ln in lines if ln and not ln.startswith("Validator")]
    conc = [ln for ln in rows if "*" not in ln.split(",")[1]]
    native_wild = [ln for ln in rows if "*" in ln.split(",")[1]]
    synth = []
    have = {tuple(ln.split(",")[:2]) for ln in rows}
    for ln in conc:
        f = ln.split(",")
        toks = f[1].split("_")
        if str(seed_len) not in toks:
            continue
        w = "_".join("*" if t == str(seed_len) else t for t in toks)
        if (f[0], w) not in have:
            have.add((f[0], w))
            synth.append(",".join([f[0], w] + f[2:]))
    out = {}
    for name, body in (("exact", conc), ("native", rows), ("synth", conc + synth)):
        p = ms / f"table_{name}.csv"
        p.write_text("\n".join(head + body) + "\n", encoding = "utf-8")
        os.chmod(p, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
        out[name] = str(p)
    return out, {"n_rows": len(rows), "n_concrete": len(conc), "n_native_wild": len(native_wild), "n_synth": len(synth),
                 "native_wild_sample": native_wild[:10], "synth_sample": synth[:10],
                 "concrete_seed_rows": sum(1 for ln in conc if str(seed_len) in ln.split(",")[1].split("_"))}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True)
    ap.add_argument("--out", required = True, type = Path)
    ap.add_argument("--venv", required = True, type = Path)
    ap.add_argument("--torch-spec", default = "torch==2.15.0+rocm7.14")
    ap.add_argument("--torch-index", default = "https://download.pytorch.org/whl/rocm7.14")
    ap.add_argument("--transformers", default = "5.26.0")
    ap.add_argument("--trl", default = "1.19.0")
    ap.add_argument("--peft", default = "0.21.3")
    ap.add_argument("--zoo-repo", default = "https://github.com/unslothai/unsloth-zoo")
    ap.add_argument("--zoo-sha", required = True)
    ap.add_argument("--models", default = "unsloth/Qwen3-0.6B,unsloth/Qwen3-1.7B")
    ap.add_argument("--seed-len", type = int, default = 4000)
    ap.add_argument("--n-lens", type = int, default = 12)
    ap.add_argument("--min-len", type = int, default = 1500)
    ap.add_argument("--max-len", type = int, default = 6000)
    ap.add_argument("--order", default = "default,wild_synth,exact,wild_native,default,wild_synth,wild_native,default,exact@seed,default@seed")
    ap.add_argument("--tune-ms", type = int, default = 15)
    ap.add_argument("--tune-timeout", type = int, default = 5400)
    ap.add_argument("--feature-zoo-sha", default = "", help = "zoo commit with UNSLOTH_ROCM_TUNABLEOP: base (--zoo-sha) vs this")
    ap.add_argument("--feature-only", action = "store_true")
    ap.add_argument("--unsloth-sha", default = "", help = "unsloth commit checked out under the state checkout (worktree)")
    ap.add_argument("--feature-order", default = "zbase,zhead,zbase,zhead,zhead,zbase")
    args = ap.parse_args()
    args.out = args.out.resolve()
    out_dir = args.out.parent / "fm02"
    out_dir.mkdir(parents = True, exist_ok = True)
    scratch = args.out.parent.parent.parent / "fm02_scratch"
    scratch.mkdir(parents = True, exist_ok = True)
    obs: dict = {"state": args.state, "checkout": args.checkout, "args": {k: str(v) for k, v in vars(args).items()}}

    def dump():
        args.out.write_text(json.dumps(obs, indent = 2, default = str), encoding = "utf-8")

    obs["git_head"] = subprocess.run(["git", "rev-parse", "HEAD"], cwd = args.checkout, capture_output = True,
                                     text = True, encoding = "utf-8").stdout.strip()
    if args.unsloth_sha and args.state == "head":
        src = scratch / "unsloth_src"
        if not src.exists():
            subprocess.run(["git", "clone", "-q", "--filter=blob:none", "https://github.com/unslothai/unsloth", str(src)], check = False)
        wt = Path(args.checkout) / "_w" / f"u{args.unsloth_sha[:8]}"
        if not wt.exists():
            subprocess.run(["git", "fetch", "-q", "origin", args.unsloth_sha], cwd = src, check = False)
            subprocess.run(["git", "worktree", "add", "-q", "--detach", str(wt), args.unsloth_sha], cwd = src, check = False)
        args.checkout = str(wt)
        obs["unsloth_checkout"] = str(wt)
        obs["unsloth_git_head"] = subprocess.run(["git", "rev-parse", "HEAD"], cwd = wt, capture_output = True,
                                                 text = True, encoding = "utf-8").stdout.strip()
    if args.state != "head":
        obs["_skipped"] = ["everything: the measurement runs inside the head state only"]
        dump()
        return 0
    log = out_dir / "env_build.log"
    venv = args.venv.resolve()
    py = str(venv / "bin" / "python")
    info: dict = {"python": py}
    if not (venv / ".fm02_ready").is_file():
        uv = shutil.which("uv")
        steps = [("venv", [uv, "venv", "-q", "--seed", "--python", sys.executable, str(venv)] if uv else
                  [sys.executable, "-m", "venv", str(venv)]),
                 ("torch", pip_cmd(py) + ["--index-url", args.torch_index, "--extra-index-url", PYPI, *args.torch_spec.split()]),
                 ("stack", pip_cmd(py) + ["--extra-index-url", PYPI, f"transformers=={args.transformers}", f"trl=={args.trl}",
                                          f"peft=={args.peft}", *STACK]),
                 ("unsloth_meta", pip_cmd(py) + ["--extra-index-url", PYPI, "--no-deps", "unsloth", "unsloth_zoo"])]
        info["steps"] = {}
        for name, cmd in steps:
            rc = sh(cmd, log, timeout = 3000)
            info["steps"][name] = rc
            if rc != 0:
                info["error"] = f"step {name} rc={rc}"
                info["log_tail"] = tail(log)
                obs["env"] = info
                dump()
                return 0
        (venv / ".fm02_ready").write_text("ok", encoding = "utf-8")
    obs["env"] = info
    zoo = scratch / "zoo"
    if not zoo.exists():
        rc = sh(["git", "clone", "-q", "--filter=blob:none", args.zoo_repo, str(zoo)], log, timeout = 900)
        rc2 = sh(["git", "checkout", "-q", "--detach", args.zoo_sha], log, cwd = str(zoo))
        obs["zoo_clone"] = [rc, rc2]
    zoo_head = scratch / "zoo_head"
    if args.feature_zoo_sha and not zoo_head.exists():
        obs["zoo_head_clone"] = [sh(["git", "clone", "-q", "--filter=blob:none", args.zoo_repo, str(zoo_head)], log, timeout = 900),
                                 sh(["git", "fetch", "-q", args.zoo_repo, "+refs/heads/*:refs/remotes/up/*"], log, cwd = str(zoo_head), timeout = 900),
                                 sh(["git", "checkout", "-q", "--detach", args.feature_zoo_sha], log, cwd = str(zoo_head))]
        obs["zoo_head_sha"] = subprocess.run(["git", "rev-parse", "HEAD"], cwd = zoo_head, capture_output = True,
                                             text = True).stdout.strip()
    obs["zoo_head"] = subprocess.run(["git", "rev-parse", "HEAD"], cwd = zoo, capture_output = True, text = True).stdout.strip()
    base_env = dict(os.environ)
    for k in list(base_env):
        if k.startswith("PYTORCH_TUNABLEOP_") or k in CLEAR:
            base_env.pop(k)
    base_env.update({"PYTHONPATH": os.pathsep.join([args.checkout, str(zoo)]), "PYTHONIOENCODING": "utf-8",
                     "PYTHONUTF8": "1", "HF_HUB_DISABLE_TELEMETRY": "1", "UNSLOTH_DISABLE_AUTO_UPDATES": "1",
                     "HF_HOME": str(scratch / "hf"), "TORCHINDUCTOR_CACHE_DIR": str(scratch / "inductor"),
                     "TRITON_CACHE_DIR": str(scratch / "triton"), "TOKENIZERS_PARALLELISM": "false"})
    dump()
    obs["models"] = {}
    mdirs = {}
    for name in [m for m in args.models.split(",") if m]:
        d = scratch / "models" / name.replace("/", "__")
        code = ("import sys; from huggingface_hub import snapshot_download as s; "
                "s(sys.argv[1], local_dir=sys.argv[2], allow_patterns=['*.json','*.safetensors','*.txt','*.model','*.jinja'])")
        rc = sh([py, "-c", code, name, str(d)], out_dir / "download.log", timeout = 1800, env = base_env)
        mdirs[name] = d
        obs["models"][name] = {"download_rc": rc, "dir": str(d)}
    dump()
    # No HF_HUB_OFFLINE: transformers resolves hub kernels (aiter-rope) online; every arm sees the same ones.
    rng = random.Random(3407)
    lens = [rng.randint(args.min_len, args.max_len) for _ in range(args.n_lens)]
    lens = [x if x != args.seed_len else x + 1 for x in lens]
    obs["lens"] = lens

    def run(tag, cmd_args, env_extra, cwd, timeout):
        o, lg = out_dir / f"{tag}.json", out_dir / f"{tag}.log"
        env = dict(base_env)
        env.update(env_extra)
        cwd.mkdir(parents = True, exist_ok = True)
        rc = sh([py, "-u", str(HERE / "fm02_cell.py"), *cmd_args, "--out", str(o)], lg, timeout = timeout, env = env, cwd = str(cwd))
        rec = load(o) if o.is_file() else {"missing_output": True}
        rec["rc"] = rc
        if rc != 0 or rec.get("error") or rec.get("missing_output"):
            rec["log_tail"] = tail(lg, 4000)
        return rec

    for name, d in mdirs.items():
        short = name.split("/")[-1]
        M = obs["models"][name]
        if M["download_rc"] != 0:
            M["error"] = "download failed"; M["log_tail"] = tail(out_dir / "download.log"); dump(); continue
        ms = scratch / short
        ms.mkdir(parents = True, exist_ok = True)
        uc = {"UNSLOTH_COMPILE_LOCATION": str(ms / "unsloth_compiled_cache")}
        cell = ["--model", str(d)]
        if args.feature_zoo_sha:
            M["feature"] = []
            tab = ms / "feature_table.csv"
            for i, arm in enumerate(args.feature_order.split(",")):
                tree = zoo if arm == "zbase" else zoo_head
                # AL1: zbase = flag OFF (the default), zhead = UNSLOTH_ROCM_TUNABLEOP=1; same zoo tree when the shas match
                env = {**uc, "UNSLOTH_ROCM_TUNABLEOP_FILE": str(tab), "PYTHONPATH": os.pathsep.join([args.checkout, str(tree)])}
                if arm == "zhead":
                    env["UNSLOTH_ROCM_TUNABLEOP"] = "1"
                had = tab.is_file()
                r = run(f"{short}_feat{i}_{arm}", cell + ["--mode", "time", "--arm", "default", "--warmup", "1",
                                                          "--lens", ",".join(map(str, [args.seed_len] + lens))],
                        env, ms / f"run_f{i}", 3600)
                r["arm"], r["table_existed"] = arm, had
                M["feature"].append(r)
                dump()
            if tab.is_file():
                shutil.copy2(tab, out_dir / f"{short}_feature_table.csv")
            if args.feature_only:
                continue
        M["tune"] = run(f"{short}_tune", cell + ["--mode", "tune", "--seed-len", str(args.seed_len)],
                        {**uc, "PYTORCH_TUNABLEOP_FILENAME": str(ms / "raw%d.csv"),
                         "PYTORCH_TUNABLEOP_MAX_TUNING_DURATION_MS": str(args.tune_ms),
                         "PYTORCH_TUNABLEOP_NUMERICAL_CHECK": "1e-2_1e-2"}, ms / "run_tune", args.tune_timeout)
        raws = sorted(ms.glob("raw*.csv"))
        M["raw_files"] = [p.name for p in raws]
        if not raws:
            M["error"] = "tuning wrote no table"; dump(); continue
        shutil.copy2(raws[0], out_dir / f"{short}_raw.csv")
        tables, M["tables"] = build_tables(raws[0], ms, args.seed_len)
        for k, p in tables.items():
            shutil.copy2(p, out_dir / f"{short}_table_{k}.csv")
        M["table_sha"] = {k: sha(Path(p)) for k, p in tables.items()}
        dump()
        tmp_tab = {"PYTORCH_TUNABLEOP_FILENAME": str(ms / "scratch_out%d.csv")}
        # engagement: one step at an unseen length, verbose log to a file, per table
        M["engage"] = {}
        for arm, tab in (("exact", "exact"), ("wild_native", "native"), ("wild_synth", "synth")):
            vf = ms / f"verbose_{arm}.log"
            r = run(f"{short}_engage_{arm}", cell + ["--mode", "time", "--arm", arm, "--table", tables[tab], "--lens", "3333",
                                                     "--warmup", "0"],
                    {**uc, **tmp_tab, "PYTORCH_TUNABLEOP_VERBOSE": "3", "PYTORCH_TUNABLEOP_VERBOSE_FILENAME": str(vf)},
                    ms / f"run_engage_{arm}", 1800)
            txt = vf.read_text(encoding = "utf-8", errors = "replace") if vf.is_file() else ""
            low = txt.lower()
            r["verbose"] = {"bytes": len(txt), "lines": txt.count("\n"), "wildcard": low.count("wildcard"),
                            "using_default": low.count("using default"), "no_result": low.count("no result"),
                            "missing_candidate": low.count("missing candidate"),
                            "sample": [ln for ln in txt.splitlines() if "ildcard" in ln][:20]}
            shutil.copy2(vf, out_dir / f"{short}_verbose_{arm}.log") if vf.is_file() and len(txt) < 20_000_000 else None
            M["engage"][arm] = r
            dump()
        M["order"] = args.order.split(",")
        M["time"] = []
        for i, arm in enumerate(M["order"]):
            base_arm = arm.split("@")[0]
            L = [args.seed_len] * len(lens) if arm.endswith("@seed") else lens
            extra = ["--arm", base_arm, "--lens", ",".join(map(str, L))]
            if base_arm != "default":
                extra += ["--table", tables[{"exact": "exact", "wild_native": "native", "wild_synth": "synth"}[base_arm]]]
            r = run(f"{short}_time{i}_{arm.replace('@', '_')}", cell + ["--mode", "time", *extra], {**uc, **tmp_tab},
                    ms / f"run_t{i}", 1800)
            r["arm"] = arm
            M["time"].append(r)
            dump()
        M["tables_unchanged"] = {k: sha(Path(p)) == M["table_sha"][k] for k, p in tables.items()}
        dump()
    return 0


if __name__ == "__main__":
    sys.exit(main())
