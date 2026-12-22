#!/usr/bin/env python3
"""Price FLUX.3 klein FP8 caches with this checkout, then load them for real and record what the card holds."""
import argparse, json, os, subprocess, sys, tempfile, time, traceback
from pathlib import Path

REPO = "unsloth/flux-3-image-klein-FP8"
ZBASE, ZFP8 = "unsloth/Z-Image-Turbo", "unsloth/Z-Image-Turbo-FP8"
ZSEED = "Z-Image-Turbo-INT8-ConvRot.safetensors"
SEED = "flux-3-image-klein-INT8-ConvRot.safetensors"
TE = "flux-3-image-klein-text_encoder-INT8-ConvRot.safetensors"
SMALL = ["*.json", "*.txt", "*.jinja"]
CASES = {
    # name: (repo, cached files, request fields)
    "seed_speed_off": (REPO, [(REPO, [*SMALL, SEED, "text_encoder/*", "vae/*"])], {"speed_mode": "off"}),
    "seed_auto": (REPO, [(REPO, [*SMALL, SEED, "text_encoder/*", "vae/*"])], {}),
    "root_encoder_auto": (REPO, [(REPO, [*SMALL, TE, "transformer/*", "vae/*"])], {}),
    # what an automatic (tool / API) load does: nothing may be downloaded
    "root_encoder_cache_only": (REPO, [(REPO, [*SMALL, TE, "transformer/*", "vae/*"])], {"local_files_only": True}),
    # companions in the base repo, denoiser seed in the FP8 repo
    "zimage_split_auto": (ZBASE, [(ZBASE, [*SMALL, "text_encoder/*", "vae/*"]), (ZFP8, [ZSEED])], {}),
    "zimage_split_speed_off": (ZBASE, [(ZBASE, [*SMALL, "text_encoder/*", "vae/*"]), (ZFP8, [ZSEED])], {"speed_mode": "off"}),
}
MIB = 1024 * 1024


def child(name, checkout, load):
    out = {"case": name}
    sys.path.insert(0, str(Path(checkout) / "studio" / "backend"))
    try:
        from huggingface_hub import snapshot_download
        repo, downloads, fields = CASES[name]
        # one download store for the run, hardlinked into this case's own cache
        store = Path(os.environ["PROBE_STORE"])
        for r, allow in downloads:
            snap = Path(snapshot_download(r, cache_dir=store, allow_patterns=allow, ignore_patterns=["variants/*"]))
            top = Path(os.environ["HF_HUB_CACHE"]) / snap.parents[1].name
            (top / "refs").mkdir(parents=True, exist_ok=True)
            (top / "refs" / "main").write_text(snap.name)
            import fnmatch
            for f in snap.rglob("*"):
                rel = f.relative_to(snap).as_posix()
                if f.is_file() and any(fnmatch.fnmatch(rel, a) for a in allow) and not rel.startswith("variants/"):
                    dst = top / "snapshots" / snap.name / rel
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    os.link(os.path.realpath(f), dst)
        import torch
        from core.inference import gpu_arbiter as arb, gpu_residency as gr
        from core.inference.diffusion import get_diffusion_backend
        from core.inference.diffusion_device import resolve_diffusion_device_target
        from core.inference.diffusion_families import detect_family_for_pick
        from core.inference.diffusion_memory import snapshot_device_memory
        from models.inference import DiffusionLoadRequest
        out["module"] = gr.__file__
        out["memory_kind"] = snapshot_device_memory(resolve_diffusion_device_target(ordinal=0)).memory_kind
        req = DiffusionLoadRequest(model_path=repo, model_kind="pipeline").model_copy(update=fields)
        t0 = time.time()
        need = gr.media_load_need_mib(arb.DIFFUSION, req, 0)
        out["price_s"] = round(time.time() - t0, 2)
        out["price_mib"] = need.weights_mib if need else None
        out["price_total_mib"] = sum(need.values()) if need else None
        be = get_diffusion_backend()
        out["planned"] = be._pipeline_planned_denoiser_scheme(
            detect_family_for_pick(repo, None, None), base=repo, kind="pipeline", transformer_quant=None,
            speed_mode=fields.get("speed_mode"), gpu_ordinal=0, repo_id=repo)
        if load:
            torch.cuda.init(); before = torch.cuda.memory_allocated(0)
            be.begin_load(repo, model_kind="pipeline", gpu_ordinal=0, **fields)
            end = time.time() + 1500
            while time.time() < end:
                p = be.load_progress()
                if p.get("phase") in ("ready", "error"):
                    break
                time.sleep(1)
            out["phase"], out["load_error"] = p.get("phase"), p.get("error")
            torch.cuda.synchronize()
            out["held_mib"] = round((torch.cuda.memory_allocated(0) - before) / MIB)
            out["load_peak_mib"] = round(torch.cuda.max_memory_allocated(0) / MIB)
            st = be.status()
            out["status"] = {k: str(v)[:200] for k, v in st.items() if any(s in k for s in ("quant", "offload", "dtype", "speed_mode"))}
            pipe = getattr(be._state, "pipe", None)
            comp = {}
            for c in ("transformer", "text_encoder", "vae"):
                m = getattr(pipe, c, None)
                if hasattr(m, "parameters"):
                    ts = [*m.parameters(), *m.buffers()]
                    comp[c] = {"mib": round(sum(t.numel() * t.element_size() for t in ts) / MIB),
                               "devices": sorted({t.device.type for t in ts}), "dtypes": sorted({str(t.dtype) for t in ts})}
            out["components"] = comp
            torch.cuda.reset_peak_memory_stats(0)
            t0 = time.time()
            be.generate(prompt="a red fox in snow", width=1024, height=1024, steps=4, seed=1)
            torch.cuda.synchronize()
            out["render_s"] = round(time.time() - t0, 1)
            out["render_peak_mib"] = round((torch.cuda.max_memory_allocated(0) - before) / MIB)
    except Exception:
        out["error"] = traceback.format_exc()[-1500:]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", default="head"); ap.add_argument("--checkout", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--case"); ap.add_argument("--no-load", action="store_true")
    a = ap.parse_args()
    if a.case:
        Path(a.out).write_text(json.dumps(child(a.case, a.checkout, not a.no_load)), encoding="utf-8"); return
    import torch
    res = {"state": a.state, "torch": torch.__version__, "hip": getattr(torch.version, "hip", None),
           "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
           "total_mib": torch.cuda.get_device_properties(0).total_memory // MIB if torch.cuda.is_available() else None, "cases": {}}
    base = os.environ.get("RUNNER_TEMP") or tempfile.gettempdir()
    os.environ.setdefault("PROBE_STORE", os.path.join(base, "probe_store"))
    names = [n for n in CASES if not (res["hip"] and n == "zimage_split_speed_off")]  # 23 GB download, NVIDIA only
    for name in names:
        # one Hugging Face home per state and case: a load adds files the next price would read
        with tempfile.TemporaryDirectory(dir=base, ignore_cleanup_errors=True) as d:
            f = Path(d) / "o.json"
            env = {**os.environ, "HF_HOME": d + "/hf", "HF_HUB_CACHE": d + "/hf/hub", "UNSLOTH_STUDIO_HOME": d + "/studio"}
            cmd = [sys.executable, os.path.abspath(__file__), "--state", a.state, "--checkout", a.checkout, "--out", str(f), "--case", name]
            if a.no_load or a.state != "head":
                cmd.append("--no-load")
            p = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace", timeout=2400)
            res["cases"][name] = json.loads(f.read_text(encoding="utf-8")) if f.is_file() else {"error": f"rc {p.returncode}: {p.stdout[-1200:]}"}
            print(a.state, name, json.dumps(res["cases"][name])[:1500], flush=True)
        Path(a.out).write_text(json.dumps(res), encoding="utf-8")


if __name__ == "__main__":
    main()
