#!/usr/bin/env python3
"""Radeon 8060S (Linux) over Studio's HTTP routes: the same edits on the merge base and on the change, same seeds, one server per tree. --plan kontext, native or flux."""
import argparse, base64, hashlib, io, json, os, secrets, shutil, signal, socket, subprocess, sys, threading, time
from pathlib import Path
H = Path(__file__).resolve().parent / "r33o"; sys.path.insert(0, str(H)); import hubpin
p = argparse.ArgumentParser(); p.add_argument("--state", default = "head"); p.add_argument("--checkout"); p.add_argument("--out", default = "out/obs_head.json"); p.add_argument("--plan"); p.add_argument("--lim", type = float, default = 75)
a, _ = p.parse_known_args(); out = Path(a.out).resolve(); out.parent.mkdir(parents = True, exist_ok = True); T0 = time.time(); r = {"state": a.state, "plan": a.plan, "runs": []}; save = lambda: out.write_text(json.dumps(r, indent = 1), encoding = "utf-8"); save()
if a.state != "head": sys.exit(0)
tmp = Path(os.environ.get("R33_TMP") or os.environ.get("RUNNER_TEMP") or "/tmp") / "r33o"; tmp.mkdir(parents = True, exist_ok = True); pw = "r33o-" + secrets.token_hex(8); O = out.parent / "r33o"; O.mkdir(exist_ok = True)
head = Path(os.path.abspath(a.checkout)) / "studio" / "backend"; TREE = {"head": head, "base": head.parents[1].parent / "base" / "studio" / "backend"}
env = {k: v for k, v in os.environ.items() if "TOKEN" not in k and "API_KEY" not in k}
env.update(HF_HOME = str(tmp / "hf"), HF_HUB_CACHE = str(tmp / "hf/hub"), HF_XET_CACHE = str(tmp / "hf/xet"), HF_ASSETS_CACHE = str(tmp / "hf/assets"), HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", PYTHONUNBUFFERED = "1", PYTHONUTF8 = "1", UNSLOTH_DISABLE_AUTO_UPDATES = "1", UNSLOTH_SD_CPP_TAG = "master-982-0518b34-u44c0022")
SRV = [0]; KEEP = " Keep everything else exactly the same."
KG = dict(model_path = "unsloth/FLUX.1-Kontext-dev-GGUF", gguf_filename = "flux1-kontext-dev-Q4_K_M.gguf")
MODEL = {"f3p": dict(model_path = "unsloth/flux-3-image-klein-GGUF", gguf_filename = "flux-3-image-klein-Q4_K_M.gguf", engine = "sd_cpp"), "f3m": dict(model_path = "unsloth/flux-3-image-klein-GGUF", gguf_filename = "flux-3-image-klein-Q4_K_M.gguf", engine = "sd_cpp"), "f3b": dict(model_path = "black-forest-labs/flux-3-image-klein-base", transformer_quant = "int8", engine = "diffusers"), "f3n": dict(model_path = "unsloth/flux-3-image-klein-GGUF", gguf_filename = "flux-3-image-klein-Q4_K_M.gguf", engine = "sd_cpp"), "f3": dict(model_path = "black-forest-labs/flux-3-image-klein", transformer_quant = "int8", engine = "diffusers"), "mem": dict(KG, engine = "diffusers"), "kontext": dict(KG, engine = "diffusers"), "native": dict(KG, engine = "sd_cpp"), "flux": dict(model_path = "black-forest-labs/flux-3-image-klein", transformer_quant = "int8", engine = "diffusers")}
MODEL.update(json.loads(os.environ.get("R33_MODELS") or "{}"))
STREET = ("street", "Make the white car red." + KEEP, 21); DOOR = ("door", "Change the red bicycle to bright yellow." + KEEP, 23); ROAD = ("road", "Add a brown dog sitting in the middle of the road." + KEEP, 22)
LIGHT = ("light", "Add a small sailing boat on the horizon at the left." + KEEP, 25); BRIDGE = ("bridge", "Add a small red kayak on the stream below the bridge." + KEEP, 11); SOFA = ("sofa", "Change the green sofa to dark blue velvet." + KEEP, 12)
ALL = [STREET, DOOR, LIGHT, BRIDGE, SOFA]; F3 = lambda px, *P: [(f"{q[0]}{px}", *q, px) for q in P]
# arm: (tree, server switches, steps, [(name, picture, instruction, seed, resolution or None)])
BIG = F3(2048, STREET, DOOR, LIGHT) + F3(1536, ROAD); SIZES = [("street1184", *STREET, (1184, 880)), ("bridge1920", *BRIDGE, (1920, 1088)), ("street2048", *STREET, (2048, 1536))]
NAT = F3(2048, STREET) + F3(1536, DOOR) + F3(1024, STREET, DOOR, LIGHT)
JOB = {"f3m": dict(guidance = None, arms = {"head": ("head", {}, 16, NAT), "base": ("base", {}, 16, F3(1024, STREET, DOOR, LIGHT))}), "f3b": dict(guidance = None, arms = {"head": ("head", {}, 16, F3(2048, STREET)), "base": ("base", {}, 16, F3(2048, STREET))}), "f3p": dict(guidance = None, arms = {"base": ("base", {}, 16, F3(2048, STREET) + F3(1536, DOOR)), "head": ("head", {}, 16, F3(2048, STREET) + F3(1536, DOOR))}), "f3n": dict(guidance = None, arms = {"head": ("head", {}, 16, NAT), "base": ("base", {}, 16, NAT)}), "f3": dict(guidance = None, arms = {"spaced": ("head", {"R33O_FLUX3": "spaced"}, 16, BIG), "base": ("base", {}, 16, BIG + F3(768, ROAD)), "full": ("head", {"R33O_FLUX3": "output"}, 16, F3(768, ROAD) + BIG)}),
       "mem": dict(guidance = 2.5, arms = {"fit": ("head", {}, 2, SIZES), "one": ("head", {"UNSLOTH_DIFFUSION_KONTEXT_REFERENCE_MATCH": "0"}, 2, SIZES), "nat": ("head", {"R33O_ENGINE": "sd_cpp"}, 2, SIZES)}), "kontext": dict(guidance = 2.5, arms = {"head": ("head", {}, 20, [(q[0], *q, None) for q in ALL] + [("street_again", *STREET, None)]), "base": ("base", {}, 20, [(q[0], *q, None) for q in ALL]), "trained": ("head", {"R33O_KONTEXT": "trained"}, 20, [(q[0], *q, None) for q in (BRIDGE, LIGHT, SOFA)])}),
       "native": dict(guidance = 2.5, arms = {"head": ("head", {}, 16, [(q[0], *q, None) for q in (STREET, BRIDGE)]), "base": ("base", {}, 16, [(q[0], *q, None) for q in (STREET, BRIDGE)])}),
       "flux": dict(guidance = None, arms = {"head": ("head", {"R33O_FLUX3": "output"}, 16, F3(512, STREET, ROAD, DOOR, LIGHT) + F3(2048, STREET, DOOR, LIGHT)), "base": ("base", {}, 16, F3(512, STREET, ROAD, DOOR, LIGHT) + F3(2048, STREET, DOOR, LIGHT))})}[a.plan]


def card_mib(root):
    """Memory of the card and of the RAM it shares (MiB) that the server and its children hold through the graphics driver."""
    kids, todo, seen = {}, [root], {}
    for p in Path("/proc").iterdir():
        if p.name.isdigit():
            try: kids.setdefault(int((p / "stat").read_text().rsplit(")", 1)[1].split()[1]), []).append(int(p.name))
            except Exception: pass
    while todo:
        pid = todo.pop(); todo += kids.get(pid, [])
        try: files = list(Path(f"/proc/{pid}/fdinfo").iterdir())
        except Exception: continue
        for f in files:
            try: q = dict(l.split(":", 1) for l in f.read_text().splitlines() if l.startswith("drm-"))
            except Exception: continue
            if "drm-client-id" in q: seen[q["drm-client-id"].strip()] = sum(int(v.split()[0]) for k, v in q.items() if k in ("drm-memory-vram", "drm-memory-gtt"))
    return sum(seen.values()) >> 10


def stop(srv):
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try: os.killpg(srv.pid, sig); srv.wait(100); return
        except Exception: pass


def page_size(size, px):
    """The page's "Match Image 1" at a resolution (match_source_size: 16 px grid, at most 2048 a side)."""
    q = size[0] / size[1]; area = px * px
    while True:
        w, h = round((area * q) ** 0.5 / 16) * 16, round((area / q) ** 0.5 / 16) * 16
        if max(w, h) <= 2048: return w, h
        area *= 0.9


def edit(c, x, name, pic, text, seed, steps, px):
    from PIL import Image
    k = {"name": name, "steps": steps}; extra = dict(zip(("width", "height"), px if isinstance(px, tuple) else page_size(Image.open(H / f"{pic}.jpg").size, px))) if px else {}; x["edits"].append(k); on = [True]; seen = []
    def watch():
        last = None; n = 0
        while on[0]:
            try:
                q = c.images_generate_progress(); now = (q.get("phase"), q.get("step"))
                if q.get("active") and now != last: last = now; seen.append([round(time.time() - t, 2), *now])
            except Exception: pass
            n += 1
            if a.plan == "mem" and n % 2 == 0: k["card_mib_peak"] = max(k.get("card_mib_peak", 0), card_mib(SRV[0]))
            time.sleep(0.2)
    f = dict(init_image = "data:image/jpeg;base64," + base64.b64encode((H / f"{pic}.jpg").read_bytes()).decode(), workflow = "edit", steps = steps, seed = seed, batch_size = 1, enhance_prompt = False, allow_oversized = True, live_preview = False, **extra)
    if JOB["guidance"] is not None: f["guidance"] = JOB["guidance"]
    t = time.time(); w = threading.Thread(target = watch, daemon = True); w.start()
    try:
        g = c.images_generate(text, timeout = 3000, **f)["images"][0]; k["s"] = round(time.time() - t, 1); d = c.images_file(g["id"]); im = Image.open(io.BytesIO(d)).convert("RGB")
        k.update(size = im.size, recorded = [g.get("width"), g.get("height")], px = hashlib.sha256(im.tobytes()).hexdigest()[:16]); (O / f"{a.plan}_{name}_{x['tree']}.png").write_bytes(d)
    except Exception as ex: k["error"] = str(getattr(ex, "detail", ex))[:900]
    on[0] = False; w.join(5); k["progress"] = seen; s = [q for q in seen if q[2]]
    if len(s) > 1 and s[-1][2] > s[0][2]: k["s_per_step"] = round((s[-1][0] - s[0][0]) / (s[-1][2] - s[0][2]), 2)
    print(x["tree"], json.dumps({q: v for q, v in k.items() if q != "progress"}), flush = True); save()


def serve(arm):
    from studio_client import StudioClient
    tree, switches, nsteps, edits = JOB["arms"][arm]; x = {"tree": arm, "edits": []}; r["runs"].append(x); lp = tmp / f"server_{arm}.log"; uh = tmp / f"user_{arm}"; (uh / "studio").mkdir(parents = True, exist_ok = True); be = TREE[tree]
    with socket.socket() as s: s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    e = dict(env, **switches, HF_ENDPOINT = os.environ.get("R33_HUB") or hubpin.start(), PYTHONPATH = os.pathsep.join([str(be), *filter(None, [os.environ.get("R33_PYDEPS")])]), UNSLOTH_STUDIO_PASSWORD = pw, HOME = str(uh), XDG_CACHE_HOME = str(uh / ".cache"), UNSLOTH_STUDIO_HOME = str(uh / "studio"))
    srv = subprocess.Popen([sys.executable, "run.py", "--api-only", "--host", "127.0.0.1", "--port", str(port)], cwd = be, env = e, stdout = open(lp, "w", encoding = "utf-8"), stderr = subprocess.STDOUT, start_new_session = True)
    try:
        SRV[0] = srv.pid
        c = StudioClient(f"http://127.0.0.1:{port}", username = "unsloth", password = pw, timeout = 3000)
        for _ in range(1200):
            if srv.poll() is not None: raise RuntimeError(f"server exited {srv.returncode}")
            try: c.health(); break
            except Exception: time.sleep(0.25)
        c.login()
        for i in range(3):
            t = time.time()
            try: c.images_load(timeout = 3000, poll = 0.5, **dict(MODEL[a.plan], **({"engine": switches["R33O_ENGINE"]} if "R33O_ENGINE" in switches else {}))); break
            except Exception as ex:
                print("load failed", str(getattr(ex, "detail", ex))[:600], flush = True)
                if i == 2 or srv.poll() is not None: raise
                time.sleep(60)
        q = c.images_status(); x["load_s"] = round(time.time() - t, 1); x["status"] = {k: q.get(k) for k in ("engine", "family", "gguf_filename", "transformer_quant", "text_encoder_quant", "offload_policy", "dtype", "conditioning")}; print(arm, "LOAD", x["load_s"], json.dumps(x["status"]), flush = True); save()
        for name, pic, text, seed, px in edits:
            if name not in (os.environ.get("R33_ONLY") or name).split(","): continue
            if (time.time() - T0) / 60 > a.lim: x["cut"] = name; print("CUT", name, flush = True); break
            edit(c, x, name, pic, text, seed, int(os.environ.get("R33_STEPS") or nsteps), px)
    except Exception as ex: x["error"] = str(getattr(ex, "detail", ex))[:900]
    finally:
        stop(srv); L = [l for l in lp.read_text(encoding = "utf-8", errors = "replace").splitlines() if "assword" not in l and pw not in l]; (O / f"server_{a.plan}_{arm}.log").write_text("\n".join(l[:700] for l in L if "/api/health" not in l and 'progress"' not in l), encoding = "utf-8")
        print(*[l[:300] for l in L if "R33O_" in l], sep = "\n", flush = True)
        if x.get("error"): print("ERROR", arm, x["error"], *[l[:300] for l in L][-25:], sep = "\n", flush = True)
        save(); time.sleep(3)


try:
    import torch
    r["torch"] = torch.__version__; r["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None; r["disk_free_gb"] = round(shutil.disk_usage(tmp).free / 1e9, 1); r["trees"] = {k: v.exists() for k, v in TREE.items()}; print(json.dumps(r), flush = True)
    for arm in JOB["arms"]: serve(arm)
except Exception as e: r["error"] = repr(e)[:800]
r["min"] = round((time.time() - T0) / 60, 1); save(); print("done", r["min"], "min", r.get("error"))
