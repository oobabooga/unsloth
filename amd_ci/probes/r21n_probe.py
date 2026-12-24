#!/usr/bin/env python3
"""MiniMax-H3 video INT8 on Auto with one LoRA, main (M: exact 16-bit attention) against the change (P: INT8 from step 3), and the same model without a LoRA with INT8 attention off (N) and on Auto (A).
864x480, 124 frames, 8 steps, two prompts, seeds 1 to 3; a new Studio server per arm, mirrored order. First one short clip on the change: it must take INT8, or nothing else runs."""
import argparse, hashlib, json, os, re, secrets, signal, socket, subprocess, sys, threading, time
from pathlib import Path
HERE = Path(__file__).resolve().parent / "r21n"; sys.path.insert(0, str(HERE if HERE.exists() else HERE.parent))
p = argparse.ArgumentParser(); p.add_argument("--state", default = "head"); p.add_argument("--checkout"); p.add_argument("--base"); p.add_argument("--head"); p.add_argument("--python", default = sys.executable); p.add_argument("--out", required = True)
a, _ = p.parse_known_args(); out = Path(a.out).resolve(); out.parent.mkdir(parents = True, exist_ok = True); T0 = time.time(); LIM = float(os.environ.get("R21N_LIMIT_MIN", "180")); r = {"state": a.state, "runs": []}
tmp = Path(os.environ.get("RUNNER_TEMP") or os.environ.get("R21N_TMP") or "/tmp") / "r21n"; home = tmp / "home"; home.mkdir(parents = True, exist_ok = True); pw = "r21n-" + secrets.token_hex(8); fresh = [True]
env = {k: v for k, v in os.environ.items() if "TOKEN" not in k and "API_KEY" not in k and k not in ("VIRTUAL_ENV", "PYTHONDONTWRITEBYTECODE") and not k.startswith("UNSLOTH_")}
env.update(HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", PYTHONUNBUFFERED = "1", PYTHONUTF8 = "1", UNSLOTH_DISABLE_AUTO_UPDATES = "1", UNSLOTH_STUDIO_HOME = str(home), HF_HOME = os.environ.get("R21N_HF") or str(tmp / "hf")); env.pop("HF_HUB_CACHE", None); env.pop("HUGGINGFACE_HUB_CACHE", None)
save = lambda: out.write_text(json.dumps(r, indent = 1), encoding = "utf-8")
LORA = [("Jojocodex/minimax-h3-Camera-Motion-lora:camera_motion_h3_lora_v1_1000_pruned.safetensors", 1.0)]
PROMPTS = {"fox": "a red fox walks through fresh snow in a pine forest, soft morning light", "boat": "a sailing boat crosses a calm bay at sunset, gulls above the mast"}
KEEP = re.compile(r"h3_attn|video\.loaded|lora|out of memory|OutOfMemory|load_failed|offload|recompil|h3_gemm|int8", re.I); TINY = bool(os.environ.get("R21N_STUB"))


def clip(c, x, name, prompt, seed, frames = 124, steps = 8):
    if (time.time() - T0) / 60 > LIM: raise RuntimeError("time limit")
    t = time.time(); seen = {}; c.video_generate(prompt, width = 864, height = 480, num_frames = frames, steps = steps, seed = seed)
    while True:
        q = c.video_generate_progress(timeout = 60); now = time.time() - t
        if q.get("active") and q.get("step") and q.get("phase") in (None, "denoise"): seen.setdefault(q["step"], now)
        if q.get("phase") == "decode": seen.setdefault("decode", now)
        if not q.get("active") and (q.get("phase") in ("completed", "failed", "cancelled") or q.get("error")): break
        if time.time() - t > 2400: raise RuntimeError("clip timeout")
        time.sleep(0.1)
    k = {"name": name, "seed": seed, "s": round(time.time() - t, 2), "at": {str(i): round(v, 2) for i, v in seen.items()}}; x["clips"].append(k)
    if 3 in seen and 8 in seen: k["exact_step_s"] = round((seen[3] - seen[1]) / 2, 3) if 1 in seen else None; k["later_step_s"] = round((seen[8] - seen[3]) / 5, 3)
    if q.get("phase") != "completed": raise RuntimeError(f"clip {q.get('phase')}: {q.get('error')}")
    d = c.get(q["video"]["url"], raw = True) if q["video"].get("url") else c.video_file(q["video"]["id"]); out.with_name(f"{x['arm']}_{name}_{seed}.mp4").write_bytes(d); k["mp4"] = hashlib.sha256(d).hexdigest()[:16]
    print(x["arm"], k, flush = True); save()


def load(c, x, loras, **kw):
    t = time.time(); st = c.video_load("MiniMaxAI/MiniMax-H3", timeout = 5400, poll = 0.3, **({"loras": loras} if loras else {}), **kw) or {}
    v = st.get("resolved") or {}; o = st.get("speed_optims") or []
    x["load"] = {"s": round(time.time() - t, 1), "int8_attention": "h3_int8_attention" in o, "quant": st.get("transformer_quant"), "fuse": st.get("lora_fuse"), "specs": st.get("baked_lora_specs"), "attention": st.get("attention_backend"), "offload": st.get("offload_policy"), "optims": o, "resolved": {k: v.get(k) for k in ("attention_backend", "int8_attention")}}
    print(x["arm"], x["load"], flush = True); save(); return x["load"]


def stop(srv):
    try: os.killpg(srv.pid, signal.SIGTERM); srv.wait(60)
    except Exception:
        try: os.killpg(srv.pid, signal.SIGKILL)
        except Exception: pass


def serve(arm, tree, body):
    from studio_client import StudioClient
    x = {"arm": arm, "clips": [], "at_min": round((time.time() - T0) / 60, 1)}; r["runs"].append(x); lp = tmp / f"server_{arm}.log"; srv = None
    with socket.socket() as s: s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    e = dict(env, PYTHONPATH = str(tree), **({"UNSLOTH_STUDIO_PASSWORD": pw} if fresh[0] else {})); fresh[0] = False
    try:
        srv = subprocess.Popen([a.python, "run.py", "--api-only", "--host", "127.0.0.1", "--port", str(port)], cwd = tree, env = e, stdout = open(lp, "w", encoding = "utf-8"), stderr = subprocess.STDOUT, start_new_session = True)
        c = StudioClient(f"http://127.0.0.1:{port}", username = "unsloth", password = pw, timeout = 3000)
        for _ in range(400):
            if srv.poll() is not None: raise RuntimeError(f"server exited {srv.returncode}")
            try: c.health(); break
            except Exception: time.sleep(1)
        c.login(); body(c, x)
    except Exception as ex: x["error"] = str(getattr(ex, "detail", ex))[:800]
    finally:
        if srv: time.sleep(1); stop(srv)
        L = [l for l in lp.read_text(encoding = "utf-8", errors = "replace").splitlines() if "assword" not in l and pw not in l] if lp.exists() else []
        x["events"] = [l[:420] for l in L if KEEP.search(l)][:70]
        if x.get("error"): x["log_tail"] = [l[:300] for l in L][-30:]; print("ERROR", arm, x["error"], *x["log_tail"][-12:], sep = "\n", flush = True)
        save(); time.sleep(4)
    return x


def short(c, x):
    v = load(c, x, LORA); clip(c, x, "short", PROMPTS["fox"], 1, 124, 4)
    if not (v["int8_attention"] and v["quant"] == "int8" and v["fuse"] == "side_branch"): raise RuntimeError(f"the change did not take INT8 attention with a LoRA here: {v}")
def pair(loras, seeds, want, **kw):
    def body(c, x):
        v = load(c, x, loras, **kw); assert v["quant"] == "int8" and v["int8_attention"] is want, v
        for s in seeds:
            for n, q in PROMPTS.items(): clip(c, x, n, q, s)
    return body


SEEDS = (1, 2, 3)
ARMS = [("M1", "base", pair(LORA, (1,), False)), ("P1", "head", pair(LORA, (1,), True)), ("A", "head", pair(None, SEEDS, True)), ("N", "head", pair(None, SEEDS, False, int8_attention = "off")),
        ("P2", "head", pair(LORA, (2,), True)), ("M2", "base", pair(LORA, (2,), False)), ("M3", "base", pair(LORA, (3,), False)), ("P3", "head", pair(LORA, (3,), True))]


def timing():
    c = {(x["arm"][0], k["name"], k["seed"]): k for x in r["runs"] for k in x["clips"] if k["name"] in PROMPTS and k.get("later_step_s")}; rows = []
    for s in SEEDS:   # the second clip of a server: the first one still compiles
        m, q = c.get(("M", "boat", s)), c.get(("P", "boat", s))
        if m and q: rows.append({"seed": s, "main_step": m["later_step_s"], "change_step": q["later_step_s"], "main_first2": m["exact_step_s"], "change_first2": q["exact_step_s"], "main_clip": m["s"], "change_clip": q["s"], "step_time_20_steps": round((2 * (q["exact_step_s"] or m["later_step_s"]) + 18 * q["later_step_s"]) / (20 * m["later_step_s"]), 4), "clip_time": round(q["s"] / m["s"], 4)})
    r["timing"] = rows; print("TIMING", *rows, sep = "\n", flush = True); save()


rc = 1
try:
    if a.state == "head":
        head = Path(a.head) if a.head else Path(a.checkout).resolve() / "studio" / "backend"; base = Path(a.base) if a.base else head.parents[1].parent / "base" / "studio" / "backend"; trees = {"head": head, "base": base}
        r["trees"] = {k: "and not adapters" in (d / "core/inference/video_minimax_h3_attn.py").read_text(encoding = "utf-8") for k, d in trees.items()}; assert r["trees"] == {"head": False, "base": True} or TINY, r["trees"]
        g = subprocess.run([a.python, "-c", "import unsloth, unsloth_zoo, torch, av, json; print(json.dumps({'torch': torch.__version__, 'gpu': torch.cuda.get_device_name(0), 'hip': str(torch.version.hip)}))"], capture_output = True, text = True) if not TINY else None
        if g: r["env"] = (g.stdout.strip().splitlines() or [g.stderr[-600:]])[-1]; print("ENV", r["env"], flush = True); assert g.returncode == 0, g.stderr[-600:]
        if serve("W", trees["head"], short).get("error"):
            serve("W0", trees["head"], lambda c, x: load(c, x, None)); print("STOP: the short clip did not pass", flush = True)
        else:
            for arm, side, body in ARMS: serve(arm, trees[side], body)
            timing(); rc = 0
            s = subprocess.run([a.python, str((HERE if HERE.exists() else HERE.parent) / "r21n_score.py"), str(out.parent), str(tmp)], text = True); r["score_rc"] = s.returncode
            f = out.parent / "r21n_score.json"; r["score"] = json.loads(f.read_text()) if f.exists() else None
            if s.returncode: rc = 2
    else: rc = 0
except Exception as e: r["error"] = repr(e)[:800]
r["min"] = round((time.time() - T0) / 60, 1); save(); print("R21N_DONE", "rc", rc, r["min"], "min", r.get("error"), flush = True); sys.exit(rc if not a.checkout else 0)
