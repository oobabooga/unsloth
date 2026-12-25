#!/usr/bin/env python3
"""Confirming run of INT8 attention with a LoRA on MiniMax-H3 video INT8 (R21n part A). Arms: M exact 16-bit attention with a LoRA (main), P Auto (INT8 from step 3) with a LoRA (change), N exact without a LoRA, A Auto without a LoRA (both on the change).
864x480, 124 frames, 8 steps; prompts, seeds and LoRAs in r21n/plan2.json; --job SEED = 16 clips of one seed, --job cell = one short comparison with the second LoRA. Both trees carry the LoRA load fix (video_lora.py of the change)."""
import argparse, hashlib, json, os, re, secrets, signal, socket, subprocess, sys, threading, time
from pathlib import Path
HERE = Path(__file__).resolve().parent / "r21n"; sys.path.insert(0, str(HERE if HERE.exists() else HERE.parent))
p = argparse.ArgumentParser(); p.add_argument("--state", default = "head"); p.add_argument("--checkout"); p.add_argument("--base"); p.add_argument("--head"); p.add_argument("--python", default = sys.executable); p.add_argument("--out", required = True); p.add_argument("--job", default = "cell")
a, _ = p.parse_known_args(); out = Path(a.out).resolve(); out.parent.mkdir(parents = True, exist_ok = True); T0 = time.time(); LIM = float(os.environ.get("R21N_LIMIT_MIN", "145")); r = {"state": a.state, "runs": [], "job": a.job}
tmp = Path(os.environ.get("RUNNER_TEMP") or os.environ.get("R21N_TMP") or "/tmp") / "r21n"; home = tmp / "home"; home.mkdir(parents = True, exist_ok = True); pw = "r21n-" + secrets.token_hex(8); fresh = [True]
env = {k: v for k, v in os.environ.items() if "TOKEN" not in k and "API_KEY" not in k and k not in ("VIRTUAL_ENV", "PYTHONDONTWRITEBYTECODE") and not k.startswith("UNSLOTH_")}
env.update(HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", PYTHONUNBUFFERED = "1", PYTHONUTF8 = "1", UNSLOTH_DISABLE_AUTO_UPDATES = "1", UNSLOTH_STUDIO_HOME = str(home), HF_HOME = os.environ.get("R21N_HF") or str(tmp / "hf")); env.pop("HF_HUB_CACHE", None); env.pop("HUGGINGFACE_HUB_CACHE", None)
save = lambda: out.write_text(json.dumps(r, indent = 1), encoding = "utf-8")
PLAN = json.loads((HERE / "plan2.json").read_text(encoding = "utf-8")); PROMPTS = PLAN["prompts"]; LORAS = {k: [(v["spec"], v["weight"])] for k, v in PLAN["loras"].items()}; TRIGGER = {k: v["trigger"] for k, v in PLAN["loras"].items()}
KEEP = re.compile(r"h3_attn|video\.loaded|lora|out of memory|OutOfMemory|load_failed|offload|recompil|h3_gemm|int8", re.I); TINY = bool(os.environ.get("R21N_STUB"))


def clip(c, x, name, prompt, seed, lora, frames = 124, steps = 8):
    if (time.time() - T0) / 60 > LIM: raise RuntimeError("time limit")
    t = time.time(); seen = {}; c.video_generate(prompt, width = 864, height = 480, num_frames = frames, steps = steps, seed = seed)
    while True:
        q = c.video_generate_progress(timeout = 60); now = time.time() - t
        if q.get("active") and q.get("step") and q.get("phase") in (None, "denoise"): seen.setdefault(q["step"], now)
        if q.get("phase") == "decode": seen.setdefault("decode", now)
        if not q.get("active") and (q.get("phase") in ("completed", "failed", "cancelled") or q.get("error")): break
        if time.time() - t > 2400: raise RuntimeError("clip timeout")
        time.sleep(0.1)
    k = {"name": name, "seed": seed, "lora": lora, "prompt": prompt, "s": round(time.time() - t, 2), "at": {str(i): round(v, 2) for i, v in seen.items()}}; x["clips"].append(k)
    if {1, 2, "decode"} <= set(seen) and steps == 8: k["exact_step_s"] = round(seen[2] - seen[1], 3); k["later_step_s"] = round((seen["decode"] - seen[2]) / 6, 3)
    if q.get("phase") != "completed": raise RuntimeError(f"clip {q.get('phase')}: {q.get('error')}")
    d = c.get(q["video"]["url"], raw = True) if q["video"].get("url") else c.video_file(q["video"]["id"]); out.with_name(f"{x['arm'][0]}_{name}_{seed}.mp4").write_bytes(d); k["mp4"] = hashlib.sha256(d).hexdigest()[:16]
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


def group(seed, sets, want, plain = False, **kw):   # plain: the same prompts, trigger word included, without the LoRA
    def body(c, x):
        key = None if plain else sets[0][0]; v = load(c, x, LORAS[key] if key else None, **kw); x["want"] = want
        if not TINY: assert v["quant"] == "int8" and v["int8_attention"] is want and (plain or v["fuse"] == "side_branch"), v
        for lora, names in sets:
            for n in names: clip(c, x, n, TRIGGER[lora] + PROMPTS[n], seed, lora)
    return body


def arms(job):
    """[(arm, tree, body)]; N and A run on the change: without a LoRA its attention code is the one of main."""
    if job == "cell":   # fox is not one of the four prompts: this cell only shows that the second LoRA loads, attaches and changes the clip
        PROMPTS["fox"] = "a woman in a red coat walks a dog through fresh snow in a pine forest, soft morning light"; s = [("people", ["fox"])]
        return [("P_people", "head", group(7, s, True)), ("M_people", "base", group(7, s, False)), ("N", "head", group(7, s, False, True, **OFF))]
    seed = int(job); g = PLAN["clips"][job]; cam, ppl = (("camera", g["camera"]),), (("people", g["people"]),); both = cam + ppl
    return [("N", "head", group(seed, both, False, True, **OFF)), ("M_camera", "base", group(seed, cam, False)), ("P_camera", "head", group(seed, cam, True)), ("P_people", "head", group(seed, ppl, True)), ("M_people", "base", group(seed, ppl, False)), ("A", "head", group(seed, both, True, True))]


OFF = {"int8_attention": "off"}   # exact attention, as main has it without a LoRA when the option is off


rc = 1
try:
    if a.state == "head":
        head = Path(a.head) if a.head else Path(a.checkout).resolve() / "studio" / "backend"; base = Path(a.base) if a.base else head.parents[1].parent / "base" / "studio" / "backend"; trees = {"head": head, "base": base}
        r["trees"] = {k: "and not adapters" in (d / "core/inference/video_minimax_h3_attn.py").read_text(encoding = "utf-8") for k, d in trees.items()}; assert r["trees"] == {"head": False, "base": True} or TINY, r["trees"]
        L = "core/inference/video_lora.py"; (base / L).write_bytes((head / L).read_bytes())   # the load fix of the other PR on both sides
        dig = lambda d: {f.relative_to(d).as_posix(): hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted((d / "core").rglob("*.py")) + sorted((d / "routes").rglob("*.py"))}
        u, w = dig(base), dig(head); r["differ"] = sorted(k for k in u.keys() | w.keys() if u.get(k) != w.get(k)); r["load_fix"] = "_native_layers_as_linears(module)" in (base / L).read_text(encoding = "utf-8"); print("DIFFER", r["differ"], "LOAD FIX", r["load_fix"], flush = True)
        assert TINY or (r["load_fix"] and r["differ"] == ["core/inference/video.py", "core/inference/video_minimax_h3_attn.py"]), r["differ"]
        g = subprocess.run([a.python, "-c", "import unsloth, unsloth_zoo, torch, av, json; print(json.dumps({'torch': torch.__version__, 'gpu': torch.cuda.get_device_name(0), 'hip': str(torch.version.hip)}))"], capture_output = True, text = True) if not TINY else None
        if g: r["env"] = (g.stdout.strip().splitlines() or [g.stderr[-600:]])[-1]; print("ENV", r["env"], flush = True); assert g.returncode == 0, g.stderr[-600:]
        for arm, side, body in arms(a.job): serve(arm, trees[side], body)
        n = sum(1 for x in r["runs"] for k in x["clips"] if k.get("mp4")); r["clips"] = n; rc = 0 if n == (3 if a.job == "cell" else 16) else 2
    else: rc = 0
except Exception as e: r["error"] = repr(e)[:800]
r["min"] = round((time.time() - T0) / 60, 1); save(); print("R21N_DONE", "rc", rc, r["min"], "min", r.get("error"), flush = True); sys.exit(rc if not a.checkout else 0)
