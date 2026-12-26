#!/usr/bin/env python3
"""Radeon 8060S (Linux) over Studio's HTTP routes: Wan 2.2 5B at 20 steps / Guidance 5 (B, merge base) against few-step LoRAs on the change (H; S and U are H with another sampler shift / sampler; D = the full 16-bit repository)."""
import argparse, hashlib, json, os, secrets, shutil, signal, socket, subprocess, sys, time
from pathlib import Path
H = Path(__file__).resolve().parent / "r30l"; sys.path.insert(0, str(H)); import hubpin
p = argparse.ArgumentParser(); p.add_argument("--state", default = "head"); p.add_argument("--checkout"); p.add_argument("--out", default = "out/obs_head.json"); p.add_argument("--order", default = "B,U,H,S,D"); p.add_argument("--frames", type = int, default = 49)
a, _ = p.parse_known_args(); out = Path(a.out).resolve(); out.parent.mkdir(parents = True, exist_ok = True); T0 = time.time(); LIM = float(os.environ.get("R30L_LIMIT_MIN", "165")); r = {"state": a.state, "runs": []}
tmp = Path(os.environ.get("RUNNER_TEMP") or "/tmp") / "r30l"; tmp.mkdir(parents = True, exist_ok = True); pw = "r30l-" + secrets.token_hex(8)
env = {k: v for k, v in os.environ.items() if "TOKEN" not in k and "API_KEY" not in k}
env.update(HF_HOME = str(tmp / "hf"), HF_HUB_CACHE = str(tmp / "hf/hub"), HF_XET_CACHE = str(tmp / "hf/xet"), HF_ASSETS_CACHE = str(tmp / "hf/assets"), HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", PYTHONUNBUFFERED = "1", PYTHONUTF8 = "1", UNSLOTH_DISABLE_AUTO_UPDATES = "1")
os.environ.update({k: env[k] for k in ("HF_HOME", "HF_HUB_CACHE")}); save = lambda: out.write_text(json.dumps(r, indent = 1), encoding = "utf-8")
P = ["A red fox trots through fresh snow at the edge of a pine forest, morning light, the camera follows at low height.",
     "Aerial shot along a rocky coast at sunset, waves break against the cliffs, a small white lighthouse on the point."]
TURBO = "Kijai/WanVideo_comfy:LoRAs/Wan22-Turbo/Wan22_TI2V_5B_Turbo_lora_rank_64_fp16.safetensors"; FAST = "Kijai/WanVideo_comfy:FastWan/Wan2_2_5B_FastWanFullAttn_lora_rank_128_bf16.safetensors"
# per tree: (LoRA, strength, clips), a clip = (prompt, steps, guidance, tag); steps None = nothing is sent
PLAN = {"B": [(None, 0, [(0, 2, 5.0, "warm"), (0, 20, 5.0, "plain20"), (1, 20, 5.0, "plain20"), (0, 4, 1.0, "plain4")]), (TURBO, 1, [])],
        "U": [(TURBO, 1, [(0, 2, 1.0, "warm"), (0, 4, 1.0, "turbo4"), (1, 4, 1.0, "turbo4")]), (TURBO, 0, [(0, 20, 5.0, "zero20")]), (TURBO, 1, [(0, 4, 1.0, "back4")]), (FAST, 1, [(0, 4, 1.0, "fast4"), (1, 4, 1.0, "fast4")])],
        "H": [(TURBO, 1, [(0, 2, 1.0, "warm"), (0, None, None, "turbo"), (1, None, None, "turbo")]), (FAST, 1, [(0, None, None, "fast"), (1, None, None, "fast"), (0, 4, 1.0, "fast4")])],
        "S": [(TURBO, 1, [(0, 2, 1.0, "warm"), (0, None, None, "turbo"), (1, None, None, "turbo")]), (FAST, 1, [(0, None, None, "fast"), (1, None, None, "fast")])],
        "D": [(TURBO, 1, [(0, 2, 1.0, "warm"), (0, None, None, "turbo"), (1, None, None, "turbo")])]}


def trees(base, head):
    """S = the change with the LoRA makers' shift 5 instead of 8; U = the change with the model's own sampler."""
    out = {"B": base, "H": head, "D": head}
    for k, f, old, new in (("S", "video_families.py", "comfy_flow_shift = 8.0", "comfy_flow_shift = 5.0"), ("U", "diffusion_lora.py", '"wan2.2-ti2v-5b",\n        %d,\n        scheduler = _WAN_EULER,', '"wan2.2-ti2v-5b",\n        %d,')):
        root = tmp / f"tree_{k}"; shutil.copytree(head.parents[1], root, ignore = shutil.ignore_patterns(".git", "frontend", "node_modules", "tests")); g = root / "studio/backend/core/inference" / f; t = g.read_text(encoding = "utf-8")
        if k == "S": assert old in t; t = t.replace(old, new, 1)
        else:
            for n in (3, 4): assert old % n in t; t = t.replace(old % n, new % n, 1)
        g.write_text(t, encoding = "utf-8"); out[k] = root / "studio" / "backend"
    return out


def frames(f):
    import av
    with av.open(str(f)) as c: return [fr.to_ndarray(format = "rgb24") for fr in c.decode(video = 0)]


def clip(c, x, i, steps, g, tag):
    if (time.time() - T0) / 60 > LIM: raise RuntimeError("time limit")
    t = time.time(); k = {"p": i, "tag": tag, "asked": [steps, g], "marks": []}; x["clips"].append(k); last = None
    c.video_generate(P[i], width = 1280, height = 704, num_frames = a.frames, seed = 5150 + i, **({} if steps is None else {"steps": steps, "guidance": g}))
    while True:
        q = c.video_generate_progress(timeout = 300); now = time.time() - t; m = (q.get("phase"), q.get("step"), q.get("total_steps"))
        if m != last: k["marks"].append([round(now, 2), *m]); last = m
        if not q.get("active") and (q.get("phase") in ("completed", "failed", "cancelled") or q.get("error")): break
        if now > 3600: raise RuntimeError("clip timeout")
        time.sleep(0.25)
    k["s"] = round(time.time() - t, 2)
    if q.get("phase") != "completed": raise RuntimeError(f"clip {q.get('phase')}: {q.get('error')}")
    f = out.with_name(f"{x['arm']}_p{i}_{tag}.mp4"); f.write_bytes(c.video_file(q["video"]["id"])); k["file"] = f.name; k["recorded"] = {z: q["video"].get(z) for z in ("guidance", "steps", "width", "height", "num_frames", "fps")}
    h = hashlib.sha256(); got = frames(f); [h.update(z.tobytes()) for z in got]; k.update(px = h.hexdigest()[:16], frames = len(got), shape = list(got[0].shape)); print(x["arm"], json.dumps({z: k[z] for z in k if z != "marks"}), flush = True); save()


def stop(srv):
    try: os.killpg(srv.pid, signal.SIGTERM); srv.wait(200)
    except Exception:
        try: os.killpg(srv.pid, signal.SIGKILL)
        except Exception: pass


def serve(arm, be):
    from studio_client import StudioClient
    x = {"arm": arm, "clips": []}; r["runs"].append(x); lp = tmp / f"server_{arm}.log"
    with socket.socket() as s: s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    uh = tmp / f"user_{arm}"; (uh / "studio").mkdir(parents = True, exist_ok = True)
    e = dict(env, HF_ENDPOINT = hubpin.start(), PYTHONPATH = str(be), HOME = str(uh), XDG_CACHE_HOME = str(uh / ".cache"), UNSLOTH_STUDIO_HOME = str(uh / "studio"), UNSLOTH_STUDIO_PASSWORD = pw)
    srv = subprocess.Popen([sys.executable, "run.py", "--api-only", "--host", "127.0.0.1", "--port", str(port)], cwd = be, env = e, stdout = open(lp, "w", encoding = "utf-8"), stderr = subprocess.STDOUT, start_new_session = True)
    try:
        c = StudioClient(f"http://127.0.0.1:{port}", username = "unsloth", password = pw, timeout = 3000)
        for _ in range(1200):
            if srv.poll() is not None: raise RuntimeError(f"server exited {srv.returncode}")
            try: c.health(); break
            except Exception: time.sleep(0.25)
        c.login(); x["loads"] = []
        for lora, w, plan in PLAN[arm]:
            t = time.time(); f = {} if arm == "D" else {"gguf_filename": "Wan2.2-TI2V-5B-Q4_K_M.gguf"}; L = {"lora": lora, "strength": w}; x["loads"].append(L)
            try: c.video_load("Wan-AI/Wan2.2-TI2V-5B-Diffusers" if arm == "D" else "unsloth/Wan2.2-TI2V-5B-GGUF", timeout = 3000, poll = 0.3, **f, **({"loras": [{"id": lora, "weight": w}]} if lora else {}))
            except Exception as ex:
                L["refused"] = str(getattr(ex, "detail", ex))[:500]; print(arm, "LOAD", json.dumps(L), flush = True); save()
                if arm == "B" and lora: continue
                raise
            st = c.video_status(); L.update(s = round(time.time() - t, 2), status = {k: z for k, z in st.items() if k in ("repo_id", "gguf_filename", "transformer_quant", "text_encoder_quant", "offload_policy", "dtype", "defaults", "device", "baked_lora_specs", "lora_fuse", "lora_strength_in_place")}); print(arm, "LOAD", json.dumps(L)[:1300], flush = True); save()
            for spec in plan: clip(c, x, *spec)
    except Exception as ex: x["error"] = str(getattr(ex, "detail", ex))[:900]
    finally:
        stop(srv); x["events"] = [l[:300] for l in lp.read_text(encoding = "utf-8", errors = "replace").splitlines() if "video.lora" in l or "scheduler" in l][:60] if lp.exists() else []; L = [l for l in lp.read_text(encoding = "utf-8", errors = "replace").splitlines() if "assword" not in l and pw not in l] if lp.exists() else []
        out.with_name(f"server_{arm}.log").write_text("\n".join(l[:900] for l in L if "/api/health" not in l and "progress\"" not in l), encoding = "utf-8")
        if x.get("error"): print("ERROR", arm, x["error"], *[l[:300] for l in L][-25:], sep = "\n", flush = True)
        save(); time.sleep(3)


try:
    import torch
    from importlib.metadata import version
    r["torch"] = torch.__version__; r["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None; r["disk_free_gb"] = round(shutil.disk_usage(tmp).free / 1e9, 1); r["versions"] = {}
    for n in ("diffusers", "transformers", "torchao", "peft"):
        try: r["versions"][n] = version(n)
        except Exception as e: r["versions"][n] = repr(e)[:80]
    print(json.dumps(r), flush = True)
    if a.state == "head":
        head = Path(os.environ["STUDIO_HEAD_BACKEND"]) if not a.checkout else Path(os.path.abspath(a.checkout)) / "studio" / "backend"; base = Path(os.environ["STUDIO_BASE_BACKEND"]) if not a.checkout else head.parents[1].parent / "base" / "studio" / "backend"
        r["trees"] = {k: (z / "core/inference/video_lora_diffs.py").exists() for k, z in (("base", base), ("head", head))}; assert r["trees"] == {"base": False, "head": True}, r["trees"]
        T = trees(base, head)
        for arm in a.order.split(","): serve(arm, T[arm])
except Exception as e: r["error"] = repr(e)[:800]
r["min"] = round((time.time() - T0) / 60, 1); save(); print("done", r["min"], "min", r.get("error"))
