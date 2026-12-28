#!/usr/bin/env python3
"""Radeon 8060S, Windows: a GGUF file read with the code of two trees, one server per start, then what can be done with the file.
--plan MODEL:ARM:FLAGS,... ARM = main, patch, one (patch with one thread, as on a hard disk). FLAGS: p page open 10 s before Load, x first picture or clip,
f file tests while loaded and after Unload, c files not in RAM, s streamed blocks, l with a LoRA, t stopped 1.3 s after Load and loaded again. Model B = the bench of the ways to read (after a Wan start)."""
import argparse, ctypes, hashlib, json, os, re, secrets, shutil, socket, subprocess, sys, threading, time
from pathlib import Path
H = Path(__file__).resolve().parent / "r35p"; sys.path.insert(0, str(H)); import hubpin
p = argparse.ArgumentParser(); p.add_argument("--state", default = "head"); p.add_argument("--checkout"); p.add_argument("--out", default = "out/obs_head.json"); p.add_argument("--plan"); p.add_argument("--lim", type = float, default = 40)
a, _ = p.parse_known_args(); out = Path(a.out).resolve(); out.parent.mkdir(parents = True, exist_ok = True); T0 = time.time(); r = {"state": a.state, "runs": []}; save = lambda: out.write_text(json.dumps(r, indent = 1), encoding = "utf-8"); save()
if a.state != "head": sys.exit(0)
WIN = os.name == "nt"; tmp = Path(os.environ.get("RUNNER_TEMP") or "/tmp") / "r35pw"; tmp.mkdir(parents = True, exist_ok = True); O = out.parent / "r35p"; O.mkdir(exist_ok = True); PF = tmp / "pw.txt"; NEW = not PF.exists(); NEW and PF.write_text("r35p-" + secrets.token_hex(8)); pw = PF.read_text()
be = Path(os.path.abspath(a.checkout)) / "studio" / "backend"; uh = tmp / "user" / "studio"; uh.mkdir(parents = True, exist_ok = True)
env = {k: v for k, v in os.environ.items() if "TOKEN" not in k and "API_KEY" not in k}
env.update(HF_HOME = str(tmp / "hf"), HF_HUB_CACHE = str(tmp / "hf/hub"), HF_XET_CACHE = str(tmp / "hf/xet"), HF_ASSETS_CACHE = str(tmp / "hf/assets"), HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", PYTHONUNBUFFERED = "1", PYTHONUTF8 = "1", UNSLOTH_DISABLE_AUTO_UPDATES = "1", UNSLOTH_STUDIO_HOME = str(uh))
CLIP = "a red fox trots through fresh snow in a pine forest at dawn, its breath steaming, soft golden light between the trees"
PIC = "a baker lifts a tray of warm bread out of a stone oven and smiles, flour on the apron, a wooden kitchen"
QR, WR = "unsloth/Qwen-Image-2.1-GGUF", "QuantStack/Wan2.2-T2V-A14B-GGUF"
MODELS = {"Q4": ("images", QR, ["qwen-image-2.1-Q4_K_M.gguf"], "prithivMLmods/Qwen-Image-2.1-Natural-Exposure-LoRA"), "Q8": ("images", QR, ["qwen-image-2.1-Q8_0.gguf"], None),
          "Z": ("images", "unsloth/Z-Image-Turbo-GGUF", ["z-image-turbo-Q8_0.gguf"], None),
          "A": ("video", WR, [f"{x}Noise/Wan2.2-T2V-A14B-{x}Noise-Q4_K_M.gguf" for x in ("High", "Low")], "lightx2v/Wan2.2-Distill-Loras")}


class Status(ctypes.Structure):
    _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [(n, ctypes.c_ulonglong) for n in ("total", "avail", "page_total", "page_avail", "v_total", "v_avail", "v_ext")]


def pc():
    """(free RAM, promised memory, promise limit) of the whole PC in GiB."""
    if not WIN: return 0.0, 0.0, 0.0
    s = Status(); s.length = ctypes.sizeof(s); ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s)); return tuple(round(x / 2**30, 2) for x in (s.avail, s.page_total - s.page_avail, s.page_total))


class Watch(threading.Thread):
    def __init__(self, path): super().__init__(daemon = True); self.f = open(path, "w"); self.rows = []; self.on = True; self.start()
    def run(self):
        while self.on:
            v = (round(time.time(), 2), *pc()); self.rows.append(v); self.f.write(" ".join(map(str, v)) + "\n"); time.sleep(0.1)
    def span(self, t, u):
        q = [v for v in self.rows if t <= v[0] <= u]; return {"min_free_ram": min(v[1] for v in q), "max_promised": max(v[2] for v in q), "limit": q[-1][3]} if q else None
    def end(self): self.on = False; self.join(); self.f.close()


def found(repo, name):
    q = sorted((tmp / "hf/hub" / ("models--" + repo.replace("/", "--")) / "snapshots").glob("*/" + name)); return q[-1].resolve() if q else None


def through(f, n = None, at = 0):
    """Read n bytes of f from at on, GiB/s."""
    b = bytearray(8 << 20); left = n or f.stat().st_size; k = left; t = time.time()
    with open(f, "rb", buffering = 0) as h:
        h.seek(at)
        while left > 0:
            g = h.readinto(b)
            if not g: break
            left -= g
    return round((k - left) / 2**30 / max(time.time() - t, 1e-6), 2)


def out_of_ram(files):
    """An unbuffered open drops a file from the file cache when nobody else has it open."""
    if not WIN: return
    k = ctypes.WinDLL("kernel32", use_last_error = True); k.CreateFileW.restype = ctypes.c_void_p; k.CreateFileW.argtypes = (ctypes.c_wchar_p, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_void_p, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_void_p)
    k.CloseHandle.argtypes = (ctypes.c_void_p,)
    for f in files:
        h = k.CreateFileW(str(f), 0x80000000, 7, None, 3, 0x20000000, None)
        if h and h != ctypes.c_void_p(-1).value: k.CloseHandle(h)


def attempt(fn, wait):
    t = time.time(); err = None
    while True:
        try: fn(); return {"ok": True, "after_s": round(time.time() - t, 2), **({"first_error": err} if err else {})}
        except OSError as e:
            err = err or f"{type(e).__name__} {getattr(e, 'winerror', None) or e.errno}"
            if time.time() - t > wait: return {"ok": False, "first_error": err}
            time.sleep(0.05)


def file_tests(f, wait):
    """rename, replace as a downloader does, write into it, write it anew, delete; the file is whole again afterwards."""
    bak = tmp / "bak" / f.name; o = {}; new, side = f.with_name(f.name + ".r35pnew"), f.with_name(f.name + ".r35pside"); first = bak.open("rb").read(1 << 20); size = bak.stat().st_size
    def rename(): os.rename(f, side); os.rename(side, f)
    def into():
        with open(f, "r+b") as h: h.write(first)
    def anew():
        with open(f, "wb") as h, open(bak, "rb") as g: shutil.copyfileobj(g, h, 8 << 20)
    def delete():
        os.remove(f)
        if f.exists(): raise OSError(1, "still there")
    o["rename"] = attempt(rename, wait); shutil.copyfile(bak, new); o["replace"] = attempt(lambda: os.replace(new, f), 3); o["write_into"] = attempt(into, 3); o["write_anew"] = attempt(anew, 3); o["delete"] = attempt(delete, 3)
    if new.exists(): new.unlink()
    if side.exists() and not f.exists(): os.rename(side, f)
    if not f.exists() or f.stat().st_size != size: o["restore"] = attempt(lambda: shutil.copyfile(bak, f), 30)
    return o


BUILT = set()


def trees():
    d = H.parent.parent / "patches" / "r35p.diff"; root = be.parent.parent; names = [x for x in re.findall(r"^\+\+\+ b/(\S+)$", d.read_text(encoding = "utf-8"), re.M) if "/tests/" not in x]; e = dict(os.environ, GIT_CEILING_DIRECTORIES = str(tmp / "arms"))
    for arm in ("patch", "main"):
        for f in names: q = tmp / "arms" / arm / f; q.parent.mkdir(parents = True, exist_ok = True); shutil.copyfile(root / f, q)
    subprocess.run(["git", "apply", "-R", "--exclude=*/tests/*", str(d)], cwd = tmp / "arms" / "main", check = True, env = e); return names


def put(arm):
    """The files of one tree into the checkout, their digests as proof."""
    d = {}
    for f in NAMES:
        q = be.parent.parent / f; s = tmp / "arms" / ("main" if arm == "main" else "patch") / f
        if s.exists(): shutil.copyfile(s, q); os.utime(q); d[f.rsplit("/", 1)[-1]] = hashlib.sha256(q.read_bytes()).hexdigest()[:12]
        else: q.unlink(missing_ok = True); d[f.rsplit("/", 1)[-1]] = None
    return d


def bench():
    put("patch"); g = found(WR, MODELS["A"][2][0]); s = max((q for q in (tmp / "hf/hub").rglob("*") if q.is_file() and not q.is_symlink() and "text_encoder" in q.name.lower() and q.suffix == ".safetensors"), key = lambda q: q.stat().st_size, default = None); print("bench", g, s, flush = True)
    q = subprocess.run([sys.executable, str(H / "bench.py"), str(g), str(s)], cwd = be, env = dict(env, PYTHONPATH = str(be)), capture_output = True, text = True, timeout = 900); m = re.search(r"^BENCH (.*)$", q.stdout, re.M); r["bench"] = json.loads(m[1]) if m else (q.stdout + q.stderr)[-1500:]; print(json.dumps(r["bench"], indent = 1), flush = True); save()


def serve(n, model, arm, flags):
    if model == "B": return bench()
    from studio_client import StudioClient
    kind, repo, names, lora = MODELS[model]; name = f"{n}_{model}_{arm}_{flags}"; x = {"name": name, "model": model, "arm": arm, "flags": flags, "files": put(arm)}; r["runs"].append(x); save()
    if (time.time() - T0) / 60 > a.lim: x["cut"] = True; save(); return
    lp = tmp / f"server_{name}.log"; md = tmp / f"mem_{name}"; md.mkdir(exist_ok = True); shutil.copyfile(H / "hook.py", md / "sitecustomize.py")
    G = [g for g in (found(repo, q) for q in names) if g]; x["file"] = str(G[0])[-90:] if G else None
    if "c" in flags and G:
        big = [q for q in (tmp / "hf/hub").rglob("*") if q.is_file() and not q.is_symlink() and q.stat().st_size > 100 << 20]; out_of_ram(big); x["sample_gib_s"] = through(G[0], 256 << 20, G[0].stat().st_size // 2 >> 20 << 20); out_of_ram(big)
    elif G: x["warm_gib_s"] = [(through(g), through(g))[1] for g in G]
    with socket.socket() as s: s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    e = dict(env, HF_ENDPOINT = hubpin.start(), PYTHONPATH = os.pathsep.join((str(be), str(md))), R35P_MEM = str(md), R35P_ARM = arm, **({"R35P_STREAM": "1"} if "s" in flags else {}), **({"UNSLOTH_DIFFUSION_GGUF_READ_THREADS": "1"} if arm == "one" else {}), **({"UNSLOTH_STUDIO_PASSWORD": pw} if NEW and not n else {}))
    x["before"] = pc(); w = Watch(O / f"{name}_pc.txt")
    srv = subprocess.Popen([sys.executable, "run.py", "--api-only", "--host", "127.0.0.1", "--port", str(port)], cwd = be, env = e, stdout = open(lp, "w", encoding = "utf-8"), stderr = subprocess.STDOUT)
    log = lambda: lp.read_text(encoding = "utf-8", errors = "replace")

    def shot(tag, **kw):
        t = time.time()
        if kind == "images": g = c.images_generate(PIC, timeout = 1500, width = 1024, height = 1024, seed = 101, steps = 8, batch_size = 1, enhance_prompt = False, **kw)["images"][0]; u = time.time(); b = c.images_file(g["id"]); ext = "png"
        else:
            c.video_generate(CLIP, width = 832, height = 480, num_frames = 17, seed = 1234, steps = 4, **kw)
            while True:
                q = c.video_generate_progress(timeout = 300)
                if not q.get("active") and (q.get("phase") in ("completed", "failed", "cancelled") or q.get("error")): break
                if time.time() - t > 1500 or srv.poll() is not None: raise RuntimeError("clip timeout or server gone")
                time.sleep(0.1)
            u = time.time()
            if q.get("phase") != "completed": raise RuntimeError(f"clip {q.get('phase')}: {q.get('error')}")
            b = c.video_file(q["video"]["id"]); ext = "mp4"
        (O / f"{name}_{tag}.{ext}").write_bytes(b); x[tag] = {"s": round(u - t, 2), "sha": hashlib.sha256(b).hexdigest()[:16], "pc": w.span(t, u)}; print(name, tag, x[tag], flush = True); save()
    try:
        c = StudioClient(f"http://127.0.0.1:{port}", username = "unsloth", password = pw, timeout = 3000)
        for _ in range(1200):
            if srv.poll() is not None: raise RuntimeError(f"server exited {srv.returncode}")
            try: c.health(); break
            except Exception: time.sleep(0.1)
        c.login()
        if "p" in flags: (c.images_gallery if kind == "images" else c.video_gallery)(); time.sleep(10)
        kw = dict(model_kind = "gguf", gguf_filename = names[0], memory_mode = "low_vram" if "s" in flags else "auto"); pick = [{"id": lora, "weight": 1.0}] if "l" in flags else None
        if pick: kw.update(speed_mode = "eager") if kind == "images" else kw.update(loras = pick)
        if "t" in flags:
            (c.images_load if kind == "images" else c.video_load)(repo, wait = False, **kw); time.sleep(1.3); y = x["stop"] = {"promised": pc()[1], "read_before": len(re.findall("read into RAM|R35P read", log()))}; t = time.time(); (c.images_unload if kind == "images" else c.video_unload)(); y["answer_s"] = round(time.time() - t, 2); y["free_s"] = None
            while time.time() - t < 60:
                if pc()[1] < x["before"][1] + 6: y["free_s"] = round(time.time() - t, 2); break
                time.sleep(0.05)
            time.sleep(2); y["log"] = [l[:260] for l in log().splitlines() if "cancel" in l.lower() or "Traceback" in l][-4:]; y["read_after"] = len(re.findall("read into RAM|R35P read", log())); print(name, "STOP", y, flush = True); save()
        t = time.time(); (c.images_load if kind == "images" else c.video_load)(repo, timeout = 3000, poll = 0.1, **kw); u = time.time(); x["load_s"] = round(u - t, 2); x["pc_load"] = w.span(t, u)
        s = (c.images_status if kind == "images" else c.video_status)(); x["status"] = {k: s.get(k) for k in ("offload_policy", "memory_mode", "engine", "speed_mode", "loras", "baked_loras", "model_load_s")}
        L = log(); x["hook"] = [l[5:].strip()[:160] for l in L.splitlines() if l.startswith("R35P")]; x["log"] = [m[:300] for m in re.findall(r'"event": "([^"]*(?:fast_upload|loaded:|offload|read into RAM)[^"]*)"', L)][-8:]
        print(name, "LOAD", x["load_s"], x["pc_load"], x["hook"], x["status"], flush = True); save()
        if "x" in flags: shot("first", **({"loras": pick} if pick and kind == "images" else {}))
        if "x" in flags and model == "A" and model not in BUILT:  # the kernels of the first clip are built beside it: wait until that is over
            k = time.time(); BUILT.add(model)
            while time.time() - k < 400:
                s = log(); m = re.findall(r"prebuilding (\d+) conv3d variants", s); d = re.findall(r"prebuild child: \[(\d+)/(\d+)\]", s)
                if not m or (d and d[-1][0] == d[-1][1]): break
                time.sleep(3)
            time.sleep(15); x["build_wait_s"] = round(time.time() - k, 1)
        if "f" in flags:
            f = found(repo, names[0]); b = tmp / "bak" / f.name; b.parent.mkdir(exist_ok = True); b.exists() or shutil.copyfile(f, b)
            x["files_loaded"] = file_tests(f, 3); print(name, "LOADED", x["files_loaded"], flush = True); save(); shot("again", **({"loras": pick} if pick and kind == "images" else {}))
            t = time.time(); (c.images_unload if kind == "images" else c.video_unload)(); x["unload_s"] = round(time.time() - t, 2); x["files_unloaded"] = file_tests(f, 40); print(name, "UNLOADED", x["unload_s"], x["files_unloaded"], flush = True)
    except Exception as ex: x["error"] = str(getattr(ex, "detail", ex))[:900]
    finally:
        if WIN: subprocess.run(["taskkill", "/F", "/T", "/PID", str(srv.pid)], stdout = subprocess.DEVNULL, stderr = subprocess.DEVNULL)
        else: srv.kill()
        srv.wait(60); w.end(); L = [l for l in log().splitlines() if "assword" not in l and pw not in l]
        (O / f"server_{name}.log").write_text("\n".join(l[:900] for l in L if "/api/health" not in l and 'progress"' not in l), encoding = "utf-8")
        for f in md.glob("mem_*.txt"): shutil.copy(f, O / f"{name}_{f.name}")
        if x.get("error"): print("ERROR", name, x["error"], *[l[:300] for l in L][-25:], sep = "\n", flush = True)
        save(); time.sleep(8)


try:
    NAMES = trees(); r["pc"] = pc(); r["disk_free_gb"] = round(shutil.disk_usage(tmp).free / 1e9, 1); print(json.dumps(r), flush = True)
    for n, q in enumerate(a.plan.split(",")):
        f = q.split(":")
        try: serve(n, *f)
        except Exception as e: r["error"] = f"{q}: {e!r}"[:800]; print(r["error"], flush = True)
except Exception as e: r["error"] = repr(e)[:800]
finally: shutil.rmtree(tmp / "bak", ignore_errors = True)
r["min"] = round((time.time() - T0) / 60, 1); save(); print("done", r["min"], "min", r.get("error"))
