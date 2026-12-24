#!/usr/bin/env python3
"""Wan 2.2 5B through Studio, everything on Auto, 1280x704, 121 frames, 4 steps: GPU memory, step times and frames with and without a start frame, with and without guidance. M = main, P = the change; a new server per arm."""
import argparse, base64, hashlib, json, os, re, secrets, signal, socket, subprocess, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent; HERE = HERE / "r22g" if (HERE / "r22g").is_dir() else HERE; sys.path.insert(0, str(HERE)); E = os.environ
p = argparse.ArgumentParser(); p.add_argument("--state", default = "head"); p.add_argument("--checkout"); p.add_argument("--out", default = "out/obs_head.json")
p.add_argument("--arms", default = "M:text1,text,start,start1 P:text1,text,start,start1 P:text1,text,start,start1 M:text1,text,start,start1")
a, _ = p.parse_known_args(); out = Path(a.out).resolve(); out.parent.mkdir(parents = True, exist_ok = True); T0 = time.time(); LIM = float(E.get("R22G_LIMIT_MIN", "165")); r = {"state": a.state, "runs": []}
tmp = Path(E.get("RUNNER_TEMP") or E.get("R22G_TMP") or "/tmp") / "r22g"; home = tmp / "home"; home.mkdir(parents = True, exist_ok = True); pw = "r22g-" + secrets.token_hex(8); fresh = [True]
env = {k: v for k, v in E.items() if "TOKEN" not in k and "API_KEY" not in k and k not in ("VIRTUAL_ENV", "PYTHONDONTWRITEBYTECODE") and (not k.startswith("UNSLOTH_") or k in E.get("R22G_KEEP_ENV", "").split(","))}
env.update(HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", PYTHONUNBUFFERED = "1", PYTHONUTF8 = "1", UNSLOTH_DISABLE_AUTO_UPDATES = "1", UNSLOTH_STUDIO_HOME = str(home), HF_HOME = str(tmp / "hf")); env.pop("HF_HUB_CACHE", None); env.pop("HUGGINGFACE_HUB_CACHE", None)
env["R22G_RESET"] = E.get("R22G_RESET", "1" if a.checkout else "0"); env["R22G_REPLAY"] = "1" if a.checkout else "0"  # the shared-memory chip keeps every block loaded; on a T4 Studio plans with its own peaks
if not a.checkout: env["CUDA_VISIBLE_DEVICES"] = "0"
save = lambda: out.write_text(json.dumps(r, indent = 1), encoding = "utf-8"); MIB = 1 << 20
KEEP = re.compile(r"request peak|dit_resident|wan_|cuda_graph|bg_compile|video\.loaded|video\.memory|out of memory|OutOfMemory|load_failed|offload|compile|refus|Traceback", re.I)
PIC = base64.b64encode(next(HERE.glob("start.*")).read_bytes()).decode()
PROMPT = {"start": "The cat turns its head slowly towards the window and blinks, its whiskers move, soft daylight; a quiet room and faint birdsong.", "text": "A red fox trots through fresh snow in a pine forest at dawn, its breath steaming; soft crunch of snow and birdsong."}


REF = tmp / "ref"; REF.mkdir(exist_ok = True)


def clip(c, x, d, name):
    if (time.time() - T0) / 60 > LIM: raise RuntimeError("time limit")
    start = name.startswith("start"); (d / "clip.txt").write_text(name); t = time.time(); k = {"name": name}; x["clips"].append(k)
    try:
        c.video_generate(PROMPT["start" if start else "text"], width = 1280, height = 704, num_frames = 121, seed = 1234, steps = 4, **({"guidance": 1.0} if name.endswith("1") else {}), **({"first_frame": PIC} if start else {}))
        while True:
            try: q = c.video_generate_progress(timeout = 120)
            except Exception:
                if time.time() - t > 5400: raise
                time.sleep(2); continue
            if not q.get("active") and (q.get("phase") in ("completed", "failed", "cancelled") or q.get("error")): break
            if time.time() - t > 5400: raise RuntimeError("clip timeout")
            time.sleep(0.3)
        if q.get("phase") != "completed": k["error"] = str(q.get("error"))[:600]
        else:
            b = c.get(q["video"]["url"], raw = True) if q["video"].get("url") else c.video_file(q["video"]["id"]); out.with_name(f"{x['n']}{x['arm']}_{name}.mp4").write_bytes(b); k["mp4"] = hashlib.sha256(b).hexdigest()[:16]
    except Exception as e: k["error"] = str(getattr(e, "detail", e))[:600]
    k["s"] = round(time.time() - t, 1); k["forwards"] = [l for l in map(json.loads, (d / "mem.jsonl").read_text().splitlines()) if l["kind"] == "forward" and l["clip"] == name]
    f = k["forwards"]; k["steps_s"] = [l.get("s") for l in f]; k["rows_on"] = [l["rows_on"] for l in f].count(True); k["peak_mib"] = max([l["peak"] for l in f] or [0]) // MIB; k["above_mib"] = max([l["peak"] - l["before"] for l in f] or [0]) // MIB
    print("CLIP", x["n"], x["arm"], {q: k.get(q) for q in ("name", "s", "error", "mp4", "rows_on", "peak_mib", "above_mib", "steps_s")}, flush = True); save()


def compare(d, name, rd, rn):
    """Largest difference of the raw frames (levels of 255) and of the denoiser's outputs, against the first arm that rendered this clip."""
    import numpy as np, torch
    A, B = (np.memmap(q, np.uint8, "r") for q in (rd / f"{rn}.rgb", d / f"{name}.rgb")); k = {"frames_mb": A.size // 10**6}
    if A.size != B.size: k["size"] = [A.size, B.size]; return k
    top = over = 0; tot = 0.0; n = 1280 * 704 * 3
    for i in range(0, A.size, n): q = np.abs(A[i:i + n].astype(np.int16) - B[i:i + n]); top = max(top, int(q.max())); over += int((q > 2).sum()); tot += float(q.sum())
    k.update(frame_max = top, frame_mean = round(tot / A.size, 5), over_2_share = round(over / A.size, 7)); k["forward_max_diff"] = []
    for i in range(99):
        f, g = rd / f"{rn}.fw{i}.pt", d / f"{name}.fw{i}.pt"
        if not (f.exists() and g.exists()): break
        k["forward_max_diff"].append([round(float((u - v).abs().max()), 6) for u, v in zip(torch.load(f), torch.load(g))])
    return k


def stop(srv):
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try: os.killpg(srv.pid, sig); srv.wait(60); return
        except Exception: pass


def serve(n, arm, tree, py, names, refs):
    from studio_client import StudioClient
    d = tmp / f"d{n}{arm}"; d.mkdir(exist_ok = True); (d / "mem.jsonl").write_text(""); x = {"n": n, "arm": arm, "clips": []}; r["runs"].append(x); lp = tmp / f"server_{n}{arm}.log"; srv = None
    with socket.socket() as s: s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    e = dict(env, PYTHONPATH = str(tree), R22G_DIR = str(d), R22G_REF = str(REF), R22G_FIRST = "1" if n == 0 else "0", **({"UNSLOTH_STUDIO_PASSWORD": pw} if fresh[0] else {})); fresh[0] = False
    try:
        srv = subprocess.Popen([py, str(HERE / "run_measured.py"), "run.py", "--api-only", "--host", "127.0.0.1", "--port", str(port)], cwd = tree, env = e, stdout = open(lp, "w", encoding = "utf-8"), stderr = subprocess.STDOUT, start_new_session = True)
        c = StudioClient(f"http://127.0.0.1:{port}", username = "unsloth", password = pw, timeout = 3000)
        for _ in range(400):
            if srv.poll() is not None: raise RuntimeError(f"server exited {srv.returncode}")
            try: c.health(); break
            except Exception: time.sleep(1)
        c.login(); t = time.time(); st = c.video_load("Wan-AI/Wan2.2-TI2V-5B-Diffusers", memory_mode = "auto", timeout = 6000, poll = 0.5) or {}
        x["load"] = {"s": round(time.time() - t, 1), **{k: st.get(k) for k in ("dtype", "transformer_quant", "attention_backend", "offload_policy", "speed_mode", "speed_optims", "gguf_filename")}}; print("LOAD", n, arm, x["load"], flush = True); save()
        for name in names: clip(c, x, d, name)
    except Exception as ex: x["error"] = str(getattr(ex, "detail", ex))[:800]
    finally:
        if srv: time.sleep(1); stop(srv)
        L = [l for l in lp.read_text(encoding = "utf-8", errors = "replace").splitlines() if "assword" not in l and pw not in l] if lp.exists() else []
        x["checks"] = [l for l in map(json.loads, (d / "mem.jsonl").read_text().splitlines()) if l["kind"] in ("picture", "replay", "decode")]; print("CHECKS", n, arm, *map(json.dumps, x["checks"]), sep = "\n", flush = True)
        x["events"] = [l[:420] for l in L if KEEP.search(l)][-90:]; print("EVENTS", n, arm, *x["events"][-40:], sep = "\n", flush = True)
        if x.get("error"): x["log_tail"] = [l[:300] for l in L][-30:]; print("ERROR", n, arm, x["error"], *x["log_tail"][-15:], sep = "\n", flush = True)
        for k in x["clips"]:
            b = k["name"]
            if k.get("error") or not (d / f"{b}.rgb").exists(): continue
            ref = refs.setdefault(b, (d, b))
            if ref != (d, b):
                try: k["against_first"] = compare(d, b, *ref)
                except Exception as ex: k["against_first"] = repr(ex)[:300]
                print("DIFF", n, arm, b, k["against_first"], flush = True)
                for f in d.glob(f"{b}.*"): f.unlink()
        save(); time.sleep(4)


rc = 1
try:
    if a.state == "head":
        if a.checkout: head = Path(a.checkout).resolve() / "studio" / "backend"; trees = {"P": (head, sys.executable), "M": (head.parents[1].parent / "base" / "studio" / "backend", sys.executable)}
        else: trees = {"P": (Path(E["STUDIO_HEAD_BACKEND"]), E["STUDIO_HEAD_PYTHON"]), "M": (Path(E["STUDIO_BASE_BACKEND"]), E["STUDIO_BASE_PYTHON"])}
        r["trees"] = {k: (t / "core/inference/video_wan_time_rows.py").exists() for k, (t, _) in trees.items()}; assert r["trees"] == {"P": True, "M": False}, r["trees"]
        subprocess.run(["uv", "pip", "install", "-q", "--python", trees["P"][1], "pytest", "pytest-asyncio"], env = env) if __import__("shutil").which("uv") else None
        t = subprocess.run([trees["P"][1], "-m", "pytest", "-q", "-o", "addopts=", "tests/test_video_wan_time_rows.py", "tests/test_video_wan_fused_rocm.py", "tests/test_video_wan_fused.py"], cwd = trees["P"][0], env = dict(env, PYTHONPATH = str(trees["P"][0])), capture_output = True, text = True); r["pytest"] = (t.stdout + t.stderr)[-3000:]; print("PYTEST", r["pytest"], flush = True)
        refs = {}
        for n, spec in enumerate(a.arms.split()): arm, names = spec.split(":"); serve(n, arm, *trees[arm], names.split(","), refs)
        ok = [k for x in r["runs"] for k in x["clips"] if not k.get("error") and k.get("forwards")]; rc = 0 if len(ok) == sum(len(s.split(":")[1].split(",")) for s in a.arms.split()) else 2
    else: rc = 0
except Exception as e: r["error"] = repr(e)[:800]
r["min"] = round((time.time() - T0) / 60, 1); save(); print("R22G_DONE", "rc", rc, r["min"], "min", r.get("error"), flush = True); sys.exit(rc if not a.checkout else 0)
