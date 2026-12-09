#!/usr/bin/env python3
"""Probe: FLUX.3 Klein (Auto) seeded replay on gfx1151 Linux (observes only; judged by criteria/kdet.py).

Each arm is a fresh process with its own fresh Studio home + Triton / Inductor caches (a first-ever session), unless
it is a returning arm (reuses an earlier arm's home). Every render: same prompt, same seed, 1024x1024, 16 steps.
Per render it hashes: the DiT inputs at every call (hidden_states = initial noise at step 0 then the latents,
encoder_hidden_states = text embeddings, timestep) and the DiT output, the VAE decode output and the final image
bytes; it records every diffusion.* log line naming a probe / race / verdict / route, the in-memory ROCm flash
verdicts, and render walls.

Arms per state (base / head):
  prefetch   load only (downloads the HF files once into the job's HF_HOME)
  n1 n2 n3   fresh home, 4 renders (natural verdicts)
  w1         n1's home again (returning user), 2 renders
  fflash     base only: fresh home, the 256-token ROCm flash bucket forced to flash (else as n*), 2 renders
  fnative    base only: same, forced to native SDPA

  python kdet_probe.py --state base --checkout states/base --out obs_base.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

MODEL = "unsloth/flux-3-image-klein"
PROMPT = "a red fox sitting in a snowy pine forest at dawn, detailed fur, soft light"
SEED = 1234
VERDICT_RE = re.compile(r"probe|race|verdict|->|tile|winograd|tunable|untimed|backend=|route|bucket|deferred|"
                        r"compile|attention", re.I)
ARMS = {"prefetch": 0, "n1": 4, "n2": 4, "n3": 4, "w1": 2, "fflash": 2, "fnative": 2}
HOME_OF = {"w1": "n1"}


def _h(t) -> str:
    """Hash of the exact values: floating tensors widen to float32 (exact for bf16 / fp16) on the host."""
    t = t.detach()
    t = t.float() if t.is_floating_point() else t
    b = t.cpu().clone().contiguous().numpy().tobytes()
    return hashlib.sha1(b + str(tuple(t.shape)).encode()).hexdigest()[:12]


def _first_tensor(x):
    import torch

    if isinstance(x, torch.Tensor):
        return x
    for name in ("sample", "images"):
        v = getattr(x, name, None)
        if isinstance(v, torch.Tensor):
            return v
    if isinstance(x, (tuple, list)) and x and isinstance(x[0], torch.Tensor):
        return x[0]
    return None


def run_arm(arm: str, checkout: str, out: Path) -> int:
    obs: dict = {"arm": arm, "renders": []}

    def save():
        out.write_text(json.dumps(obs, indent = 1, default = str), encoding = "utf-8")

    try:
        backend = Path(checkout).resolve() / "studio" / "backend"
        sys.path.insert(0, str(backend))
        import logging

        records = []
        t_import = time.perf_counter()

        class H(logging.Handler):
            def emit(self, rec):
                try:
                    msg = rec.getMessage()
                except Exception:  # noqa: BLE001
                    msg = str(rec.msg)
                if ("diffusion" in msg or "video" in msg) and VERDICT_RE.search(msg):
                    records.append([round(time.perf_counter() - t_import, 2), msg[:400]])

        logging.getLogger().addHandler(H())
        import torch

        import core.inference.diffusion_attention as att
        from core.inference.diffusion import DiffusionBackend

        obs.update({"torch": torch.__version__, "hip": torch.version.hip, "device": torch.cuda.get_device_name(0),
                    "module": sys.modules["core.inference.diffusion"].__file__,
                    "has_share_rule": hasattr(att, "_rocm_flash_attention_share")})
        force = {"fflash": True, "fnative": False}.get(arm)
        forced_hits = []
        if force is not None:
            real_wins = att._rocm_flash_wins

            def forced_wins(rec):
                if isinstance(rec, dict) and rec.get("tokens") == 256 and rec.get("kv_tokens", 256) == 256:
                    forced_hits.append(dict(rec))
                    return force
                return real_wins(rec)

            att._rocm_flash_wins = forced_wins
        eng = DiffusionBackend()
        t0 = time.perf_counter()
        eng.begin_load(MODEL, local_files_only = False, transformer_quant = None, speed_mode = "default")
        while True:
            p = eng.load_progress() or {}
            if p.get("phase") == "ready":
                break
            if p.get("phase") == "error":
                raise RuntimeError(f"load failed: {p.get('error')}")
            if time.perf_counter() - t0 > 2400:
                raise TimeoutError(f"load not ready: {p}")
            time.sleep(0.05)
        obs["load_s"] = round(time.perf_counter() - t0, 2)
        stt = eng.status() or {}
        obs["resolved"] = str(stt.get("resolved"))[:600]
        save()
        if ARMS[arm] == 0:
            obs["verdict"] = "ok"
            obs["log"] = records
            save()
            return 0
        pipe = eng._state.pipe
        cur: dict = {}
        dit = pipe.transformer

        def pre(mod, args, kwargs):
            try:
                hs = kwargs.get("hidden_states", args[0] if args else None)
                ehs = kwargs.get("encoder_hidden_states", args[1] if len(args) > 1 else None)
                ts = kwargs.get("timestep")
                cur.setdefault("dit", []).append({
                    "in": _h(hs) if hs is not None else None,
                    "txt": _h(ehs) if ehs is not None else None,
                    "t": _h(ts) if ts is not None else None})
            except Exception as e:  # noqa: BLE001
                cur.setdefault("hook_errors", []).append(repr(e)[:200])

        def post(mod, args, kwargs, output):
            try:
                t = _first_tensor(output)
                if cur.get("dit"):
                    cur["dit"][-1]["out"] = _h(t) if t is not None else None
            except Exception as e:  # noqa: BLE001
                cur.setdefault("hook_errors", []).append(repr(e)[:200])

        hooks = [dit.register_forward_pre_hook(pre, with_kwargs = True),
                 dit.register_forward_hook(post, with_kwargs = True)]
        vae = getattr(pipe, "vae", None)
        orig_decode = getattr(vae, "decode", None)
        if orig_decode is not None:
            def decode(*a, **k):
                r = orig_decode(*a, **k)
                try:
                    t = _first_tensor(r)
                    cur.setdefault("vae", []).append(_h(t) if t is not None else None)
                except Exception as e:  # noqa: BLE001
                    cur.setdefault("hook_errors", []).append(repr(e)[:200])
                return r

            vae.decode = decode
        for i in range(ARMS[arm]):
            cur.clear()
            torch.cuda.synchronize()
            t = time.perf_counter()
            res = eng.generate(prompt = PROMPT, width = 1024, height = 1024, steps = 16, guidance = 1.0, seed = SEED)
            torch.cuda.synchronize()
            wall = round(time.perf_counter() - t, 3)
            img = (res or {}).get("images") or []
            ih = []
            for im in img:
                try:
                    ih.append(hashlib.sha1(im.tobytes()).hexdigest()[:12])
                except Exception:  # noqa: BLE001
                    ih.append(hashlib.sha1(str(im).encode()).hexdigest()[:12])
            if img and i == 0:
                try:
                    img[0].save(out.parent / f"{out.stem}_r0.png")
                except Exception:  # noqa: BLE001
                    pass
            obs["renders"].append({"i": i, "wall_s": wall, "image": ih, "dit": list(cur.get("dit", [])),
                                   "vae": list(cur.get("vae", [])), "hook_errors": cur.get("hook_errors", [])[:5]})
            save()
        for hk in hooks:
            hk.remove()
        obs["flash_admissions"] = {str(k): {kk: v.get(kk) for kk in ("admitted", "untimed", "cached", "flash_ms",
                                                                      "native_ms", "attention_share", "tokens",
                                                                      "kv_tokens")}
                                   for k, v in att.ROCM_FLASH_ADMISSIONS.items()}
        obs["flash_buckets"] = {str(k): v for k, v in att._ROCM_FLASH_BUCKETS.items()}
        obs["forced_hits"] = forced_hits
        obs["log_handler"] = records
        obs["verdict"] = "ok"
    except BaseException as e:  # noqa: BLE001
        obs["verdict"] = "error"
        obs["error"] = repr(e)
        obs["traceback"] = traceback.format_exc()[-5000:]
    save()
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True)
    ap.add_argument("--out", required = True)
    ap.add_argument("--arm", default = None)
    ap.add_argument("--arms", default = None)
    a, _ = ap.parse_known_args()
    out = Path(a.out)
    if a.arm:
        return run_arm(a.arm, a.checkout, out)
    arms = a.arms or ("prefetch,n1,fflash,n2,fnative,n3,w1" if a.state == "base" else "prefetch,n1,n2,n3,w1")
    obs: dict = {"state": a.state, "arms": [], "requested_arms": arms}

    def save():
        out.write_text(json.dumps(obs, indent = 1, default = str), encoding = "utf-8")

    work = out.parent / f"kdet_{a.state}"
    work.mkdir(parents = True, exist_ok = True)
    root = Path(os.environ.get("RUNNER_TEMP") or work) / f"kdet_homes_{a.state}"
    if os.environ.get("RUNNER_TEMP"):
        os.environ["HF_HOME"] = os.path.join(os.environ["RUNNER_TEMP"], "kdet_hf_home")
    os.environ["TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL"] = "1"
    os.environ.pop("CI", None)
    for i, arm in enumerate(arms.split(",")):
        if arm == "prefetch" and os.environ.get("RUNNER_TEMP") and \
                Path(os.environ["HF_HOME"], "kdet_prefetched").exists():
            continue
        home = root / HOME_OF.get(arm, arm)
        if arm not in HOME_OF:
            shutil.rmtree(home, ignore_errors = True)
        home.mkdir(parents = True, exist_ok = True)
        env = dict(os.environ)
        env.update({"UNSLOTH_STUDIO_HOME": str(home / "studio"), "TRITON_CACHE_DIR": str(home / "triton"),
                    "TORCHINDUCTOR_CACHE_DIR": str(home / "inductor"), "PYTHONUNBUFFERED": "1"})
        ao = work / f"arm{i}_{arm}.json"
        log = work / f"arm{i}_{arm}.log"
        t = time.time()
        with open(log, "w", encoding = "utf-8") as lf:
            try:
                rc = subprocess.run([sys.executable, os.path.abspath(__file__), "--state", a.state, "--checkout",
                                     a.checkout, "--out", str(ao), "--arm", arm], env = env, stdout = lf,
                                    stderr = subprocess.STDOUT, timeout = 3000).returncode
            except subprocess.TimeoutExpired:
                rc = "timeout"
        rec = {"i": i, "arm": arm, "rc": rc, "wall_s": round(time.time() - t, 1), "log": str(log)}
        try:
            rec.update(json.loads(ao.read_text(encoding = "utf-8")))
        except Exception as e:  # noqa: BLE001
            rec["error"] = f"no arm json: {e!r}"
        try:
            lines = log.read_text(encoding = "utf-8", errors = "replace").splitlines()
            rec["log_tail"] = lines[-30:]
            rec["log"] = [[0, ln[:400]] for ln in lines if "diffusion" in ln and VERDICT_RE.search(ln)]
        except Exception:  # noqa: BLE001
            pass
        if arm == "prefetch" and rec.get("verdict") == "ok" and os.environ.get("RUNNER_TEMP"):
            Path(os.environ["HF_HOME"], "kdet_prefetched").write_text("1", encoding = "utf-8")
        obs["arms"].append(rec)
        save()
    ok = [r for r in obs["arms"] if r.get("verdict") == "ok"]
    obs["verdict"] = "ok" if len(ok) == len(obs["arms"]) else "incomplete"
    save()
    return 0


if __name__ == "__main__":
    sys.exit(main())
