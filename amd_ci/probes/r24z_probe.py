#!/usr/bin/env python3
"""Change B of R24z: MiniMax-H3 video INT8, a LoRA taken out of the loaded model and put back. 864x480, 124 frames, 8 steps, one seed.
On the change: one server loads with the camera LoRA (clip A), takes it out (clip B), puts it back (clip C); a second server loads without a LoRA (clip D). On main: a load with the LoRA, then one without it (the time of the full load today)."""
import argparse, hashlib, json, os, re, secrets, signal, socket, subprocess, sys, threading, time
from pathlib import Path
HERE = Path(__file__).resolve().parent / "r24z"; sys.path.insert(0, str(HERE if HERE.exists() else HERE.parent))
p = argparse.ArgumentParser(); p.add_argument("--state", default = "head"); p.add_argument("--checkout"); p.add_argument("--base"); p.add_argument("--head"); p.add_argument("--python", default = sys.executable); p.add_argument("--out", required = True); p.add_argument("--job", default = "all")
a, _ = p.parse_known_args(); out = Path(a.out).resolve(); out.parent.mkdir(parents = True, exist_ok = True); T0 = time.time(); LIM = float(os.environ.get("R24Z_LIMIT_MIN", "145")); r = {"state": a.state, "runs": [], "job": a.job}
tmp = Path(os.environ.get("RUNNER_TEMP") or os.environ.get("R24Z_TMP") or "/tmp") / "r24z"; home = tmp / "home"; home.mkdir(parents = True, exist_ok = True); pw = "r24z-" + secrets.token_hex(8); fresh = [True]
env = {k: v for k, v in os.environ.items() if "TOKEN" not in k and "API_KEY" not in k and k not in ("VIRTUAL_ENV", "PYTHONDONTWRITEBYTECODE") and not k.startswith("UNSLOTH_")}
env.update(HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", PYTHONUNBUFFERED = "1", PYTHONUTF8 = "1", UNSLOTH_DISABLE_AUTO_UPDATES = "1", UNSLOTH_STUDIO_HOME = str(home), HF_HOME = os.environ.get("R24Z_HF") or str(tmp / "hf")); env.pop("HF_HUB_CACHE", None); env.pop("HUGGINGFACE_HUB_CACHE", None)
save = lambda: out.write_text(json.dumps(r, indent = 1), encoding = "utf-8")
LORA = [("Jojocodex/minimax-h3-Camera-Motion-lora:camera_motion_h3_lora_v1_1000_pruned.safetensors", 1.0)]; PROMPT = "camera motion, an elderly potter shapes a clay bowl on a spinning wheel in a sunlit workshop, hands wet with clay"
KEEP = re.compile(r"h3_attn|video\.loaded|lora|out of memory|OutOfMemory|load_failed|offload|recompil|h3_gemm|int8", re.I); TINY = bool(os.environ.get("R24Z_STUB"))


def frames_of(d):   # decoded pictures, so a new file date changes nothing
    code = "import sys, io, hashlib, av\nh = hashlib.sha256(); n = 0\nfor f in av.open(io.BytesIO(sys.stdin.buffer.read())).decode(video = 0): h.update(f.to_ndarray(format = 'rgb24').tobytes()); n += 1\nprint(h.hexdigest()[:16], n)"
    g = subprocess.run([a.python, "-c", code], input = d, capture_output = True); assert g.returncode == 0, g.stderr[-400:]; h, n = g.stdout.split(); return h.decode(), int(n)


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
    d = c.get(q["video"]["url"], raw = True) if q["video"].get("url") else c.video_file(q["video"]["id"]); out.with_name(f"{x['arm'][0]}_{name}_{seed}.mp4").write_bytes(d); k["mp4"] = hashlib.sha256(d).hexdigest()[:16]; k["frames"], k["n"] = frames_of(d)
    print(x["arm"], k, flush = True); save()


def load(c, x, loras, **kw):
    t = time.time(); st = c.video_load("MiniMaxAI/MiniMax-H3", timeout = 5400, poll = 0.3, **({"loras": loras} if loras else {}), **kw) or {}
    v = st.get("resolved") or {}; o = st.get("speed_optims") or []
    x.setdefault("loads", []).append({"s": round(time.time() - t, 1), "int8_attention": "h3_int8_attention" in o, "quant": st.get("transformer_quant"), "fuse": st.get("lora_fuse"), "specs": st.get("baked_lora_specs"), "attention": st.get("attention_backend"), "offload": st.get("offload_policy"), "optims": o, "resolved": {k: v.get(k) for k in ("attention_backend", "int8_attention")}, "switchable": st.get("switchable_loras")})
    print(x["arm"], x["loads"][-1], flush = True); save(); return x["loads"][-1]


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
        x["events"] = [l[:420] for l in L if KEEP.search(l)][:120]
        if x.get("error"): x["log_tail"] = [l[:300] for l in L][-30:]; print("ERROR", arm, x["error"], *x["log_tail"][-12:], sep = "\n", flush = True)
        save(); time.sleep(4)
    return x


def one(c, x): load(c, x, LORA); clip(c, x, "A", PROMPT, 101, True); load(c, x, None); clip(c, x, "B", PROMPT, 101, False); load(c, x, LORA); clip(c, x, "C", PROMPT, 101, True)


def two(c, x): load(c, x, None); clip(c, x, "D", PROMPT, 101, False)


def main_loads(c, x): load(c, x, LORA); load(c, x, None)


def judge():
    R = {x["arm"]: x for x in r["runs"]}; h, d, m = R["head_switch"], R["head_fresh"], R["main_loads"]; K = {k["name"]: k for x in (h, d) for k in x["clips"]}
    n = sum("video.lora_strength" in e and "changed in place" in e for e in h["events"]); n0 = sum("changed in place" in e for e in m["events"]); s = [l["s"] for l in h["loads"]]; step = K["B"]["later_step_s"] / K["D"]["later_step_s"] - 1
    return {"switch_s": s[1:], "main_full_load_s": m["loads"][1]["s"], "in_place_lines": n, "in_place_lines_main": n0, "B_is_D": K["B"]["frames"] == K["D"]["frames"], "C_is_A": K["C"]["frames"] == K["A"]["frames"], "A_is_not_B": K["A"]["frames"] != K["B"]["frames"], "step_B_against_D_pct": round(100 * step, 2),
            "PASS": bool(max(s[1:]) <= 5 and n == 2 and n0 == 0 and K["B"]["frames"] == K["D"]["frames"] and K["C"]["frames"] == K["A"]["frames"] and K["A"]["frames"] != K["B"]["frames"] and abs(step) <= 0.02)}


rc = 1
try:
    if a.state == "head":
        head = Path(a.head) if a.head else Path(a.checkout).resolve() / "studio" / "backend"; base = Path(a.base) if a.base else head.parents[1].parent / "base" / "studio" / "backend"; trees = {"head": head, "base": base}
        r["trees"] = {k: "def skip_side_branch_" in (d / "core/inference/video_lora.py").read_text(encoding = "utf-8") for k, d in trees.items()}; assert r["trees"] == {"head": True, "base": False}, r["trees"]
        g = subprocess.run([a.python, "-c", "import unsloth, unsloth_zoo, torch, av, json; print(json.dumps({'torch': torch.__version__, 'gpu': torch.cuda.get_device_name(0), 'hip': str(torch.version.hip)}))"], capture_output = True, text = True)
        r["env"] = (g.stdout.strip().splitlines() or [g.stderr[-600:]])[-1]; print("ENV", r["env"], flush = True); assert g.returncode == 0, g.stderr[-600:]
        for arm, side, body in (("head_switch", "head", one), ("head_fresh", "head", two), ("main_loads", "base", main_loads)): serve(arm, trees[side], body)
        r["verdict"] = judge(); print("VERDICT", json.dumps(r["verdict"]), flush = True); rc = 0 if r["verdict"]["PASS"] else 2
    else: rc = 0
except Exception as e: r["error"] = repr(e)[:800]
r["min"] = round((time.time() - T0) / 60, 1); save(); print("R24Z_DONE", "rc", rc, r["min"], "min", r.get("error"), flush = True); sys.exit(rc if not a.checkout else 0)
