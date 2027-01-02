"""tour.py plan | judge: same seed, same picture after an install? Rule: RULE.md. One Studio server after the other; each has an EMPTY folder of compile results and draws through Studio's own routes. Everything is written at once."""
import contextlib, hashlib, io, json, os, secrets, shutil, signal, statistics as st, subprocess, sys, time
from pathlib import Path
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H)); from studio_client import StudioClient
W = Path(os.environ["R52E_W"]); OUT = Path(os.environ["LEAN_OUT"]); PY = os.environ["R52E_PY"]; M = W / "models"; HF = os.environ["HF_HOME"]; T0 = time.time(); END = T0 + 60 * float(os.environ.get("MAX_MIN", "50")); CPU = bool(os.environ.get("R52E_CPU"))
A = "A cozy reading nook by a rain-streaked window, warm lamplight, a ginger cat asleep on a stack of old books"; PIC = dict(width=1024, height=1024); CLIP = dict(width=832, height=480, num_frames=33)
# name: (kind, model, load fields, request, pictures)      16 bit: the third picture starts the compile in the background and is still drawn without it, so the fourth is the first compiled one; INT8 and clips: from the first
F = {"sdxl": ("images", "stabilityai/stable-diffusion-xl-base-1.0|unsloth/stable-diffusion-xl-base-1.0", {}, dict(steps=20, guidance=7.0, **PIC), 6), "anima": ("images", "circlestone-labs/Anima-Base-v1.0-Diffusers", {}, dict(steps=20, guidance=4.5, **PIC), 6), "wan2.1-t2v-1.3b": ("video", "Wan-AI/Wan2.1-T2V-1.3B-Diffusers", {}, dict(steps=10, guidance=6.0, **CLIP), 4),
     "chroma": ("images", None, {}, dict(steps=8, guidance=3.5, **PIC), 6), "hunyuanimage-2.1": ("images", None, {"transformer_quant": "int8"}, dict(steps=8, guidance=3.5, width=2048, height=2048), 4)}
RADEON = os.environ.get("R52E_SET") == "radeon"
if RADEON:      # all small, nothing sent but the model: Auto decides the precision
    F = {k: ("video" if "wan" in k else "images", None, {"transformer_quant": "int8"} if k in ("qwen-image", "moss-image") else {}, dict(steps=s, guidance=g, **(CLIP if "wan" in k else PIC)), n) for k, s, g, n in (("z-image", 8, 0.0, 6), ("sdxl", 6, 7.0, 6), ("chroma", 6, 3.5, 6), ("flux.1", 6, 0.0, 6), ("qwen-image", 6, 4.0, 4), ("wan2.1-t2v-1.3b", 4, 6.0, 4), ("lumina-2", 6, 4.0, 6), ("wan2.1-t2v-14b", 3, 6.0, 4), ("moss-image", 6, 4.0, 4))}
REAL = os.environ.get("R52E_REAL")      # one family with its real files on a Radeon
if REAL: F = {REAL: {"sdxl": ("images", "stabilityai/stable-diffusion-xl-base-1.0", {}, dict(steps=20, guidance=7.0, **PIC), 6), "flux.1": ("images", "black-forest-labs/FLUX.1-schnell", {}, dict(steps=4, guidance=0.0, **PIC), 6), "qwen-image": ("images", "Qwen/Qwen-Image", {"transformer_quant": "int8"}, dict(steps=8, guidance=4.0, **PIC), 5)}[REAL]}
F = {"sdxl": ("images", "stabilityai/stable-diffusion-xl-base-1.0", {}, dict(steps=20, guidance=7.0, **PIC), 6), "zimage": ("images", "Tongyi-MAI/Z-Image-Turbo", {"transformer_quant": "int8"}, dict(steps=8, guidance=0.0, **PIC), 3), "klein4b": ("images", "black-forest-labs/FLUX.2-klein-4B", {}, dict(steps=4, guidance=1.0, **PIC), 6)}
SMALL = [x for x in F if F[x][1] is None]
log = lambda *x: print(f"[{time.time() - T0:5.0f}]", *x, flush=True)
def digest(kind, raw):
    if kind == "images":
        from PIL import Image
        return hashlib.sha256(Image.open(io.BytesIO(raw)).convert("RGB").tobytes()).hexdigest()[:12]
    import av
    h = hashlib.sha256()
    with av.open(io.BytesIO(raw)) as c: [h.update(f.to_ndarray(format="rgb24").tobytes()) for f in c.decode(video=0)]
    return h.hexdigest()[:12]
def draw(c, fam, r):
    kind, model, load, gen, n = F[fam]; gen = {**gen, **({"steps": 1, **(dict(num_frames=5, width=832, height=480) if kind == "video" else dict(width=256, height=256))} if CPU else {})}; fields = {**load, **({} if model else {"family_override": fam, "local_files_only": True}), "engine": "diffusers", **({"memory_mode": "balanced"} if r["tag"][1] == "b" else {})}; r.update(fam=fam, pics=[])
    n = 3 if CPU else n
    if CPU: fields.pop("transformer_quant", None)
    for x in (model or str(M / fam)).split("|"):      # the name a user picks; Studio takes its own copy of the repository when that one is on the disk
        try: s = time.time(); (c.images_load if kind == "images" else c.video_load)(x, timeout=600, poll=0.5, **fields); r.update(model=x, load_s=round(time.time() - s, 1)); break
        except Exception as e: r["load_error"] = f"{x}: {e!r}"[:500]
    if "load_s" not in r: raise RuntimeError(r["load_error"])
    q = c.images_status() if kind == "images" else c.video_status(); r["status"] = {k: q.get(k) for k in ("family", "transformer_quant", "dtype", "offload_policy", "speed_mode", "attention_backend", "int8_attention", "vae_tiling")}
    for i in range(n):
        s = time.time()
        if kind == "images": g = c.images_generate(A, timeout=420, seed=1000, **gen); s = time.time() - s; raw = c.images_file(g["images"][0]["id"])
        else: c.video_generate(A, seed=1000, **gen); v = c.video_wait(timeout=420, poll=0.05)["video"]; s = time.time() - s; raw = c.video_file(v["id"])
        r["pics"].append([digest(kind, raw), round(s, 3), round(time.time(), 2)])
        if r["tag"][1] != "n": time.sleep(45 if fam == "sdxl" else 25)      # the user looks at the picture
        if i in (0, 2, 3, n - 1): (OUT / "media").mkdir(exist_ok=True); (OUT / "media" / f"{r['tag']}_{fam}_{i}.{'png' if kind == 'images' else 'mp4'}").write_bytes(raw)
    q = (c.images_status() if kind == "images" else c.video_status()) or {}; r["status_end"] = {k: q.get(k) for k in ("speed_mode", "speed_optims", "attention_backend")}; (c.images_unload if kind == "images" else c.video_unload)(); r["ok"] = True
def server(arm, tag, fams):
    tag = f"{arm}{tag}"; kept = arm + "m" + tag[2:] if tag[1] == "w" else tag; D = W / "stores" / kept; tag[1] == "w" or shutil.rmtree(D, ignore_errors=True); D.mkdir(parents=True, exist_ok=True); hm = W / "homes" / kept;      # w = the usual start: home and saved compile results of the start before it
    home = hm / "studio"; home.mkdir(parents=True, exist_ok=True); shutil.rmtree(home / "auth", ignore_errors=True); pw = "r52e-" + secrets.token_hex(8); port = 8931; lf = OUT / f"{tag}.log"; hook = OUT / f"{tag}.hook.jsonl"; t = time.time(); p = None; res = []
    e = {k: v for k, v in os.environ.items() if "TOKEN" not in k and "API_KEY" not in k and k not in ("PYTHONPATH", "VIRTUAL_ENV", "PYTHONHOME")}; e.update(PYTHONPATH=os.pathsep.join(x for x in (str(H / "hook"), os.environ.get("R52E_EXTRA")) if x), R52E_HOOK=str(hook), R52E_LLAMA=str(M / "hidream-i1/text_encoder_4"), PYTHONUNBUFFERED="1", UNSLOTH_STUDIO_HOME=str(home), UNSLOTH_STUDIO_PASSWORD=pw, UNSLOTH_DISABLE_AUTO_UPDATES="1", UNSLOTH_DIFFUSION_COMPILE_CACHE_DIR=str(D), R52E_PEAK="1", R52Z_MODEL={"b": "", "g": "group"}.get(tag[1], "model"), HOME=str(hm), HF_HUB_OFFLINE="0" if any(F[f][1] for f in fams) else "1", TORCH_LOGS="recompiles")
    try:
        with open(lf, "w") as f: p = subprocess.Popen([PY, "run.py", "--host", "127.0.0.1", "--port", str(port), "--api-only"], cwd=W / f"tree_{arm}/studio/backend", env=e, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
        LIVE[0] = p.pid
        c = StudioClient(f"http://127.0.0.1:{port}", password=pw)
        while True:
            with contextlib.suppress(Exception): c.health(); c.login(); break
            if p.poll() is not None or time.time() - t > 300: raise RuntimeError(f"Studio did not start, rc {p.poll()}: {lf.read_text(errors='replace')[-800:]}")
            time.sleep(0.5)
        log("UP", tag, round(time.time() - t, 1), "s")
        for fam in fams:
            if time.time() > END - 60: log("SKIPPED for time", tag, fam); continue
            r = dict(tag=tag, arm=arm, peak="peak" in tag, t0=round(time.time(), 2)); a = lf.stat().st_size
            try: draw(c, fam, r)
            except Exception as x: r["error"] = repr(x)[:500];
            if r.get("error"):
                with contextlib.suppress(Exception): (c.images_unload if F[fam][0] == "images" else c.video_unload)()
            with open(lf, errors="replace") as f: f.seek(a); x = f.read()
            r.update(t1=round(time.time(), 2), bg=[l[:330] for l in x.splitlines() if "bg_compile:" in l or "deferred profile engaged" in l][:8], no_bundle="compile-cache: no bundle" in x, bundle="compile-cache: loaded bundle" in x, recompiles=x.count("Recompiling function"), int8_lines=[l[:400] for l in x.splitlines() if "int8 attention" in l.lower() or "int8_attention:" in l][:3], ram_lowest_mib=LIVE[1], compiled=x.count("repeated blocks"))
            rows = [json.loads(l) for l in open(hook)] if hook.exists() else []; rows = [q for q in rows if r["t0"] <= q["t"] <= r["t1"]]; r["steps"] = [[round(q["t"], 2), q["bits"]] for q in rows if q["kind"] == "step"]; r["timed"] = [[q["fn"], q["ms"]] for q in rows if q["kind"] == "timed"]; r["peaks"] = [[round(q["t"], 2), q["at"], q["mib"], q["reserved_mib"]] for q in rows if q["kind"] == "peak"]; r["hook_errors"] = [q["what"] for q in rows if q["kind"] == "error"][:3]
            with open(OUT / "results.jsonl", "a") as f: f.write(json.dumps(r) + "\n")
            res.append(r); log("FAMILY", tag, fam, "ERROR " + r["error"] if "error" in r else "", r.get("load_s"), json.dumps(r.get("status")), "no_bundle", r["no_bundle"], "timed kernels", len(r["timed"]), "summing", sum("R0_BLOCK" in json.dumps(q) for q in r["timed"]), [q[:2] for q in r["pics"]])
            if p.poll() is not None: raise RuntimeError("the server died")
    except Exception as x: log("SERVER ERROR", tag, repr(x)[:900])
    finally:
        LIVE[0] = None
        if p is not None:
            with contextlib.suppress(Exception): os.killpg(p.pid, signal.SIGTERM); p.wait(25)
            with contextlib.suppress(Exception): os.killpg(p.pid, signal.SIGKILL)      # only the group this script started
    log("SERVER", tag, round(time.time() - t), "s"); return res
def judge():
    R = [json.loads(l) for l in open(OUT / "results.jsonl")] if (OUT / "results.jsonl").exists() else []; V = {}
    for fam in F:
        for arm in "mz":
            X = [r for r in R if r["fam"] == fam and r["arm"] == arm]; ok = [r for r in X if r.get("ok") and not r["peak"]]
            if not X: continue
            def dec(r, i): e = r["pics"][i][2]; s = [t for t, _ in r["steps"] if t <= e]; return round(e - s[-1], 2) if s else None
            peaks = [[q[2], q[3]] for r in X if r["peak"] for q in r.get("peaks", []) if q[1] == "step"]; n = max(1, len(peaks) // max(1, F[fam][4])); v = dict(starts=len(ok), errors=[r["tag"] + " " + r["error"][:200] for r in X if r.get("error")], lists=[[q[0][:6] for q in r["pics"]] for r in ok], seconds=[[q[1] for q in r["pics"]] for r in ok], after_last_step=[[dec(r, i) for i in range(len(r["pics"]))] for r in ok], status=ok[0]["status"] if ok else None, optims=(ok[0].get("status_end") or {}).get("speed_optims") if ok else None, no_bundle=[r["no_bundle"] for r in ok], int8_attention=[r.get("int8_lines") for r in ok], ram_lowest_mib=[r.get("ram_lowest_mib") for r in X], peak_before_next_first_step=peaks[::n])
            if ok and len(ok[0]["pics"]) > 4: v.update(fourth=[r["pics"][3][1] for r in ok], later=round(st.median(st.median(q[1] for q in r["pics"][4:]) for r in ok), 3))
            V[f"{fam} {arm}"] = v; print("VERDICT", fam, arm, json.dumps(v), flush=True)
    (OUT / "verdict.json").write_text(json.dumps(V, indent=1))
import threading
LIVE = [None, 1 << 30, 0]
def stop_low():
    with contextlib.suppress(Exception): os.killpg(LIVE[0], signal.SIGKILL)
    LIVE[0] = None
def ram():      # the PC has 30 GB: below 2 GB free our own server is ended
    while os.path.exists("/proc/meminfo"):
        m = next(int(l.split()[1]) >> 10 for l in open("/proc/meminfo") if l.startswith("MemAvailable")); LIVE[1] = min(LIVE[1], m)
        if m < 2048 and LIVE[0]: LIVE[2] += 1; log("RAM LOW", m, "MiB free, own server is ended"); stop_low()
        time.sleep(0.5)
PLAN = [(a, f"{k}{f[0]}", [f]) for k in (1, 2, 3) for f in F if F[f][1] for a in ("mq" if k % 2 else "qm")] + [(a, k, SMALL) for a, k in (("m", 1), ("q", 1), ("m", 2), ("q", 2), ("m", 3))]      # the real models first
if RADEON: PLAN = [(a, n, SMALL) for a, n in (("m", 1), ("q", 1), ("m", 2), ("q", 2), ("m", 3))]
PLAN = [("m", "s1", ["sdxl"]), ("p", "s1", ["sdxl"]), ("p", "s2", ["sdxl"]), ("m", "s2", ["sdxl"]), ("m", "z1", ["zimage"]), ("m", "z2", ["zimage"]), ("m", "k1", ["klein4b"]), ("m", "s3", ["sdxl"]), ("p", "s3", ["sdxl"]), ("m", "peak", ["sdxl"]), ("p", "peak", ["sdxl"]), ("m", "k2", ["klein4b"])]
if REAL: PLAN = [(a, n, [REAL]) for a, n in ((("m", 1), ("q", 1), ("n", 1), ("n", 2), ("q", 2), ("m", 2), ("m", 3), ("q", 3), ("n", 3), ("m", "p"), ("n", "p")) if REAL == "sdxl" else (("m", 1), ("q", 1), ("q", 2), ("m", 2), ("m", 3), ("q", 3)))]
if __name__ == "__main__":
    if sys.argv[1] == "judge": sys.exit(judge())
    only = os.environ.get("ONLY", "").split(",") if os.environ.get("ONLY") else None; OUT.mkdir(parents=True, exist_ok=True)
    threading.Thread(target=ram, daemon=True).start()
    for arm, tag, fams in PLAN if not os.environ.get("R52E_PLAN") else json.loads(os.environ["R52E_PLAN"]): 
        fams = [f for f in fams if (not only or f in only) and os.environ.get("PART") in (None, "", "real" if F[f][1] else "small") and (F[f][1] or ((M / f / "model_index.json").exists() and not (M / f / "LEFT_OUT").exists()))]
        if fams and time.time() < END - (190 if "sdxl" in fams else 110): server(arm, tag, fams)
    judge(); log("DONE")
