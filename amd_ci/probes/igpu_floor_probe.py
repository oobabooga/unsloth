#!/usr/bin/env python3
"""PR 23351 probe: Studio Auto launch plan + real llama-server decode on a Vulkan iGPU.

Per state (its own checkout's Studio backend):
  1. real Studio Vulkan probe rows (is the device classified as a shared-memory iGPU?)
  2. plan-only sweep: Auto plan for each (model, emulated pool, row shape) in a fresh subprocess
  3. real launches: Studio itself launches llama-server at fixed emulated pools; llama.cpp's
     fitter sees the same pool through --fit-target (real free - pool); layers offloaded and
     greedy decode tok/s are read back.
Writes JSON to --out only.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.request
import zipfile
from pathlib import Path

LLAMA_TAG = "b13171-mix-fb9792b"
LLAMA_ASSET = {
    "Linux": f"app-{LLAMA_TAG}-linux-x64-vulkan.tar.gz",
    "Windows": f"app-{LLAMA_TAG}-windows-x64-vulkan.zip",
}
MODELS = {
    "inkling2_mini_q3kxl": ("unsloth/Inkling-2-Mini-GGUF", "Inkling-2-Mini-UD-Q3_K_XL.gguf"),
    "qwen3_4b_q4km": ("unsloth/Qwen3-4B-GGUF", "Qwen3-4B-Q4_K_M.gguf"),
}
SWEEP = {
    "inkling2_mini_q3kxl": [12.5, 13.0, 13.4, 13.6, 14.0, 14.5, 15.0, 16.0, 18.0, 24.0],
    "qwen3_4b_q4km": [3.0, 3.25, 3.5, 3.75, 4.0, 4.5, 5.0, 6.0, 8.0],
}
LAUNCH = [("qwen3_4b_q4km", 3.5), ("inkling2_mini_q3kxl", 13.4), ("inkling2_mini_q3kxl", 16.0)]
if os.environ.get("IGPU_LAUNCH"):  # local dev
    LAUNCH = [(k, float(v)) for k, v in (x.split(":") for x in os.environ["IGPU_LAUNCH"].split(","))]
PROMPT = "Write a short story about a lighthouse keeper who finds a message in a bottle."
N_PREDICT = 128
REPEATS = 3


def log(*a):
    print("[igpu_probe]", *a, file = sys.stderr, flush = True)


def cache_dir(args) -> Path:
    root = args.cache or os.path.join(os.environ.get("RUNNER_TEMP") or tempfile.gettempdir(), "igpu23351_cache")
    p = Path(root)
    p.mkdir(parents = True, exist_ok = True)
    return p


def ensure_llama(cache: Path, override: str | None) -> str:
    if override:
        return override
    system = platform.system()
    asset = LLAMA_ASSET[system]
    dest = cache / "llama" / system
    exe = "llama-server.exe" if system == "Windows" else "llama-server"
    found = list(dest.rglob(exe)) if dest.exists() else []
    if not found:
        dest.mkdir(parents = True, exist_ok = True)
        url = f"https://github.com/unslothai/llama.cpp/releases/download/{LLAMA_TAG}/{asset}"
        arc = cache / asset
        if not arc.exists():
            log("download", url)
            urllib.request.urlretrieve(url, arc)
        if asset.endswith(".zip"):
            with zipfile.ZipFile(arc) as z:
                z.extractall(dest)
        else:
            with tarfile.open(arc) as t:
                t.extractall(dest)
        found = list(dest.rglob(exe))
    if not found:
        raise SystemExit(f"no {exe} in {dest}")
    if system != "Windows":
        os.chmod(found[0], 0o755)
    return str(found[0])


def ensure_model(cache: Path, key: str, override_dir: str | None) -> str:
    repo, fname = MODELS[key]
    if override_dir:
        hits = list(Path(override_dir).rglob(fname))
        if hits:
            return str(hits[0])
    from huggingface_hub import hf_hub_download

    return hf_hub_download(repo, fname, local_dir = str(cache / "models" / key), token = False)


# ---------------------------------------------------------------- child: one plan / launch


def child(spec: dict) -> dict:
    checkout = spec["checkout"]
    backend_dir = os.path.join(checkout, "studio", "backend")
    sys.path.insert(0, backend_dir)
    home = spec["home"]
    os.environ.update(
        {
            "UNSLOTH_HOME": home,
            "UNSLOTH_STUDIO_HOME": os.path.join(home, "studio"),
            "LLAMA_SERVER_PATH": spec["binary"],
            "UNSLOTH_DISABLE_AUTO_UPDATES": "1",
            "HF_HUB_OFFLINE": "1",
            "HF_HUB_DISABLE_TELEMETRY": "1",
            "DO_NOT_TRACK": "1",
        }
    )
    import logging

    logging.basicConfig(level = logging.INFO, stream = sys.stderr)
    import inspect

    from core.inference import llama_cpp as L
    from routes import inference as RI
    from models.inference import LoadRequest
    from utils.models.model_config import ModelConfig

    B = L.LlamaCppBackend
    out: dict = {"studio_file": os.path.abspath(L.__file__)}
    real_rows = [dict(r) for r in B._run_vulkan_probe(spec["binary"])]
    out["real_rows"] = real_rows
    if spec.get("fake_row"):
        real_rows = [dict(spec["fake_row"])]
    if spec.get("rows_only"):
        return out
    igpu = [r for r in real_rows if r.get("is_igpu")]
    if not igpu:
        out["error"] = "no iGPU row from the real Vulkan probe"
        return out
    base_row = dict(igpu[0])
    pool_mib = int(spec["pool_gib"] * 1024)
    row = dict(base_row, free_mib = pool_mib)
    if spec["shape"] == "discrete":
        row.update(is_igpu = False, total_mib = pool_mib + 512, name = "AMD Radeon RX 7600 XT")
    B._run_vulkan_probe = staticmethod(lambda *a, **k: [dict(row)])
    out["row"] = row

    caught: dict = {}
    real_popen = subprocess.Popen
    margin = max(0, int(base_row["free_mib"]) - pool_mib)
    server_log = spec.get("server_log")

    class _Popen(real_popen):
        def __init__(self, argv, *pa, **kw):
            if (
                isinstance(argv, (list, tuple))
                and argv
                and Path(str(argv[0])).name.startswith("llama-server")
                and ("-m" in argv or "--model" in argv)
            ):
                argv = [str(x) for x in argv]
                caught["argv"] = list(argv)
                if spec["mode"] == "plan":
                    raise SystemExit(0)
                for flag in ("--fit-target", "-fitt"):
                    if flag in argv:
                        i = argv.index(flag)
                        del argv[i : i + 2]
                argv += ["--fit-target", str(margin), "--log-file", server_log]
                caught["launched_argv"] = list(argv)
            super().__init__(argv, *pa, **kw)

    subprocess.Popen = _Popen
    L.subprocess.Popen = _Popen

    request = LoadRequest(model_path = spec["model_path"], max_seq_length = 0, disable_vision = True)
    cfg_kw = dict(model_id = spec["model_path"], hf_token = None, owner_session = True, require_llama_server = True)
    csig = inspect.signature(ModelConfig.from_identifier).parameters
    config = ModelConfig.from_identifier(**{k: v for k, v in cfg_kw.items() if k in csig})

    class _Placement:
        requested_gpu_ids = None
        resolved_gpu_ids = None
        gpu_ids_are_vulkan_ordinals = False
        diffusion_kind = False

    npar = RI._resolve_parallel_slots(request, None)
    if request.n_parallel is None:
        npar = 4
    sig = inspect.signature(RI._resolve_gguf_load_intent).parameters
    kw = dict(native_grant_backed = False, chat_template_override = None, extra_args = None, placement = _Placement(), n_parallel = npar)
    intent = RI._resolve_gguf_load_intent(config, request, **{k: v for k, v in kw.items() if k in sig})
    backend = B()
    out["supports_reasoning_attr"] = None
    try:
        backend.load_model(intent)
    except SystemExit:
        pass
    except Exception as e:  # noqa: BLE001
        out["error"] = repr(e)[:800]
    out["supports_reasoning_attr"] = getattr(backend, "_supports_reasoning", None)
    out["argv"] = caught.get("argv")
    out["ctx"] = _flag(caught.get("argv"), ("-c", "--ctx-size"))
    out["np"] = _flag(caught.get("argv"), ("-np", "--parallel"))
    out["kv"] = _flag(caught.get("argv"), ("--cache-type-k", "-ctk"))
    out["fit"] = _flag(caught.get("argv"), ("--fit", "-fit"))
    out["ngl"] = _flag(caught.get("argv"), ("-ngl", "--n-gpu-layers", "--gpu-layers"))
    if spec["mode"] == "launch" and not out.get("error"):
        key = getattr(backend, "_api_key", None)
        kf = None if key else _flag(caught.get("argv"), ("--api-key-file",))
        if kf:
            try:
                key = Path(kf).read_text(encoding = "utf-8").strip().splitlines()[0].strip()
            except OSError:
                key = None
        if not key:
            key = _flag(caught.get("argv"), ("--api-key",))
        try:
            out.update(measure(backend, server_log, key))
        except Exception as e:  # noqa: BLE001
            out["measure_error"] = repr(e)[:400]
        out["fit_target_mib"] = margin
        try:
            backend.unload_model()
        except Exception as e:  # noqa: BLE001
            out["unload_error"] = repr(e)[:300]
    return out


def _flag(argv, names):
    if not argv:
        return None
    for i, t in enumerate(argv[:-1]):
        if t in names:
            return argv[i + 1]
    return None


def measure(backend, server_log: str, key) -> dict:
    url = backend.base_url() if callable(getattr(backend, "base_url", None)) else backend.base_url
    res: dict = {"base_url": url}
    hdr = {"Authorization": f"Bearer {key}"} if key else {}
    try:
        with urllib.request.urlopen(urllib.request.Request(url + "/props", headers = hdr), timeout = 30) as r:
            props = json.loads(r.read().decode("utf-8"))
        res["n_ctx_server"] = (props.get("default_generation_settings") or {}).get("n_ctx")
    except Exception as e:  # noqa: BLE001
        res["props_error"] = repr(e)[:200]
    runs = []
    for i in range(REPEATS + 1):
        body = json.dumps(
            {"prompt": PROMPT, "n_predict": N_PREDICT, "temperature": 0, "cache_prompt": False, "ignore_eos": True}
        ).encode("utf-8")
        req = urllib.request.Request(url + "/completion", data = body, headers = {"Content-Type": "application/json", **hdr})
        with urllib.request.urlopen(req, timeout = 600) as r:
            d = json.loads(r.read().decode("utf-8"))
        t = d.get("timings") or {}
        if i:  # first run is warmup
            runs.append({"decode_tps": t.get("predicted_per_second"), "prefill_tps": t.get("prompt_per_second"), "n": t.get("predicted_n")})
    res["runs"] = runs
    tps = sorted(r["decode_tps"] for r in runs if r.get("decode_tps"))
    res["decode_tps_median"] = tps[len(tps) // 2] if tps else None
    try:
        text = Path(server_log).read_text(encoding = "utf-8", errors = "replace")
    except OSError:
        text = ""
    m = re.findall(r"offloaded (\d+)/(\d+) layers to GPU", text)
    if m:
        res["layers_gpu"], res["layers_total"] = int(m[-1][0]), int(m[-1][1])
    res["fit_lines"] = [ln.strip()[:240] for ln in text.splitlines() if "llama_params_fit" in ln or "fit" in ln.lower() and "layer" in ln.lower()][:12]
    res["buffer_lines"] = [ln.strip()[:200] for ln in text.splitlines() if "model buffer size" in ln][:8]
    return res


def run_child(spec: dict, timeout: int) -> dict:
    with tempfile.NamedTemporaryFile("w", suffix = ".json", delete = False, encoding = "utf-8") as f:
        json.dump(spec, f)
        sp = f.name
    outp = sp + ".out"
    t0 = time.time()
    try:
        r = subprocess.run([sys.executable, __file__, "--child", sp, "--child-out", outp], capture_output = True, text = True, encoding = "utf-8", errors = "replace", timeout = timeout)
        rc, tail = r.returncode, (r.stderr or "")[-1500:]
    except subprocess.TimeoutExpired:
        rc, tail = "timeout", ""
    res = {}
    if os.path.exists(outp):
        res = json.loads(Path(outp).read_text(encoding = "utf-8"))
    res["_rc"] = rc
    res["_secs"] = round(time.time() - t0, 1)
    if rc != 0 or res.get("error"):
        res["_stderr_tail"] = tail
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state")
    ap.add_argument("--checkout")
    ap.add_argument("--out")
    ap.add_argument("--cache")
    ap.add_argument("--binary")
    ap.add_argument("--models-dir")
    ap.add_argument("--fake-row", help = "local dev: free_mib,total_mib,is_igpu")
    ap.add_argument("--plan-only", action = "store_true")
    ap.add_argument("--child")
    ap.add_argument("--child-out")
    a = ap.parse_args()
    if a.child:
        spec = json.loads(Path(a.child).read_text(encoding = "utf-8"))
        try:
            res = child(spec)
        except BaseException as e:  # noqa: BLE001
            import traceback

            res = {"error": repr(e)[:800], "tb": traceback.format_exc()[-2500:]}
        Path(a.child_out).write_text(json.dumps(res), encoding = "utf-8")
        return 0

    cache = cache_dir(a)
    obs: dict = {"state": a.state, "os": platform.system(), "llama_tag": LLAMA_TAG}
    binary = ensure_llama(cache, a.binary)
    obs["binary"] = binary
    paths = {k: ensure_model(cache, k, a.models_dir) for k in MODELS}
    fake = None
    if a.fake_row:
        f, t, ig = a.fake_row.split(",")
        fake = dict(index = 0, free_mib = int(f), total_mib = int(t), is_igpu = ig == "1", name = "fake iGPU", type_known = True, pci_id = "")
    home = tempfile.mkdtemp(prefix = f"igpu23351_{a.state}_")
    common = dict(checkout = os.path.abspath(a.checkout), binary = binary, home = home, fake_row = fake)
    rows = run_child(dict(common, rows_only = True, mode = "plan", shape = "igpu", pool_gib = 0, model_path = ""), 120)
    obs["real_rows"] = rows.get("real_rows")
    obs["studio_file"] = rows.get("studio_file")
    obs["rows_error"] = rows.get("error")
    sweep = []
    for key, pools in ({} if os.environ.get("IGPU_NO_SWEEP") else SWEEP).items():
        for pool in pools:
            for shape in ("igpu", "discrete"):
                r = run_child(dict(common, mode = "plan", shape = shape, pool_gib = pool, model_path = paths[key]), 300)
                sweep.append({"model": key, "pool_gib": pool, "shape": shape, **{k: r.get(k) for k in ("ctx", "np", "kv", "fit", "ngl", "error", "_rc", "supports_reasoning_attr")}, "argv": r.get("argv")})
                log(key, pool, shape, "c=", r.get("ctx"), "kv=", r.get("kv"), r.get("error") or "")
    obs["sweep"] = sweep
    launches = []
    if not a.plan_only:
        for key, pool in LAUNCH:
            slog = os.path.join(home, f"server_{key}_{pool}.log")
            r = run_child(dict(common, mode = "launch", shape = "igpu", pool_gib = pool, model_path = paths[key], server_log = slog), 1800)
            r.pop("argv", None)
            launches.append({"model": key, "pool_gib": pool, **r})
            log("launch", key, pool, "c=", r.get("ctx"), "layers", r.get("layers_gpu"), "/", r.get("layers_total"), "tps", r.get("decode_tps_median"), r.get("error") or "")
    obs["launches"] = launches
    Path(a.out).write_text(json.dumps(obs, indent = 1), encoding = "utf-8")
    shutil.rmtree(home, ignore_errors = True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
