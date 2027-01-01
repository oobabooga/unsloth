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
if REAL: F = {REAL: {"sdxl": ("images", "stabilityai/stable-diffusion-xl-base-1.0", {}, dict(steps=20, guidance=7.0, **PIC), 6), "flux.1": ("images", "black-forest-labs/FLUX.1-schnell", {}, dict(steps=4, guidance=0.0, **PIC), 6), "qwen-image": ("images", "Qwen/Qwen-Image", {"transformer_quant": "int8"}, dict(steps=4, guidance=4.0, **PIC), 4)}[REAL]}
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
    kind, model, load, gen, n = F[fam]; gen = {**gen, **({"steps": 1, **(dict(num_frames=5, width=832, height=480) if kind == "video" else dict(width=256, height=256))} if CPU else {})}; fields = {**load, **({} if model else {"family_override": fam, "local_files_only": True}), "engine": "diffusers"}; r.update(fam=fam, pics=[])
    n = 3 if CPU else n
    if CPU: fields.pop("transformer_quant", None)
    for x in (model or str(M / fam)).split("|"):      # the name a user picks; Studio takes its own copy of the repository when that one is on the disk
        try: s = time.time(); (c.images_load if kind == "images" else c.video_load)(x, timeout=2400 if REAL else 420, poll=0.5, **fields); r.update(model=x, load_s=round(time.time() - s, 1)); break
        except Exception as e: r["load_error"] = f"{x}: {e!r}"[:500]
    if "load_s" not in r: raise RuntimeError(r["load_error"])
    q = c.images_status() if kind == "images" else c.video_status(); r["status"] = {k: q.get(k) for k in ("family", "transformer_quant", "dtype", "offload_policy", "speed_mode", "attention_backend")}
    for i in range(n):
        s = time.time()
        if kind == "images": g = c.images_generate(A, timeout=420, seed=1000, **gen); s = time.time() - s; raw = c.images_file(g["images"][0]["id"])
        else: c.video_generate(A, seed=1000, **gen); v = c.video_wait(timeout=420, poll=0.05)["video"]; s = time.time() - s; raw = c.video_file(v["id"])
        r["pics"].append([digest(kind, raw), round(s, 3), round(time.time(), 2)])
        if (model and not REAL) or i in (0, 2, 3, n - 1): (OUT / "media").mkdir(exist_ok=True); (OUT / "media" / f"{r['tag']}_{fam}_{i}.{'png' if kind == 'images' else 'mp4'}").write_bytes(raw)
    q = (c.images_status() if kind == "images" else c.video_status()) or {}; r["status_end"] = {k: q.get(k) for k in ("speed_mode", "speed_optims", "attention_backend")}; (c.images_unload if kind == "images" else c.video_unload)(); r["ok"] = True
def server(arm, tag, fams):
    tag = f"{arm}{tag}"; D = W / "stores" / tag; shutil.rmtree(D, ignore_errors=True); D.mkdir(parents=True); home = W / f"home_{arm}"; home.mkdir(exist_ok=True); shutil.rmtree(home / "auth", ignore_errors=True); pw = "r52e-" + secrets.token_hex(8); port = 8931; lf = OUT / f"{tag}.log"; hook = OUT / f"{tag}.hook.jsonl"; t = time.time(); p = None; res = []
    e = {k: v for k, v in os.environ.items() if "TOKEN" not in k and "API_KEY" not in k and k not in ("PYTHONPATH", "VIRTUAL_ENV", "PYTHONHOME")}; e.update(PYTHONPATH=os.pathsep.join(x for x in (str(H / "hook"), os.environ.get("R52E_EXTRA")) if x), R52E_HOOK=str(hook), R52E_LLAMA=str(M / "hidream-i1/text_encoder_4"), PYTHONUNBUFFERED="1", UNSLOTH_STUDIO_HOME=str(home), UNSLOTH_STUDIO_PASSWORD=pw, UNSLOTH_DISABLE_AUTO_UPDATES="1", UNSLOTH_DIFFUSION_COMPILE_CACHE_DIR=str(D), R52E_PEAK="1" if "p" in tag else "", HF_HUB_OFFLINE="0" if any(F[f][1] for f in fams) else "1", TORCH_LOGS="recompiles")
    try:
        with open(lf, "w") as f: p = subprocess.Popen([PY, "run.py", "--host", "127.0.0.1", "--port", str(port), "--api-only"], cwd=W / f"tree_{arm}/studio/backend", env=e, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
        c = StudioClient(f"http://127.0.0.1:{port}", password=pw)
        while True:
            with contextlib.suppress(Exception): c.health(); c.login(); break
            if p.poll() is not None or time.time() - t > 300: raise RuntimeError(f"Studio did not start, rc {p.poll()}: {lf.read_text(errors='replace')[-800:]}")
            time.sleep(0.5)
        log("UP", tag, round(time.time() - t, 1), "s")
        for fam in fams:
            if time.time() > END - 60: log("SKIPPED for time", tag, fam); continue
            r = dict(tag=tag, arm=arm, peak="p" in tag, t0=round(time.time(), 2)); a = lf.stat().st_size
            try: draw(c, fam, r)
            except Exception as x: r["error"] = repr(x)[:500];
            if r.get("error"):
                with contextlib.suppress(Exception): (c.images_unload if F[fam][0] == "images" else c.video_unload)()
            with open(lf, errors="replace") as f: f.seek(a); x = f.read()
            r.update(t1=round(time.time(), 2), no_bundle="compile-cache: no bundle" in x, bundle="compile-cache: loaded bundle" in x, recompiles=x.count("Recompiling function"), compiled=x.count("repeated blocks"))
            rows = [json.loads(l) for l in open(hook)] if hook.exists() else []; rows = [q for q in rows if r["t0"] <= q["t"] <= r["t1"]]; r["steps"] = [[round(q["t"], 2), q["bits"]] for q in rows if q["kind"] == "step"]; r["timed"] = [[q["fn"], q["ms"]] for q in rows if q["kind"] == "timed"]; r["peaks"] = [[round(q["t"], 2), q["at"], q["mib"], q["reserved_mib"]] for q in rows if q["kind"] == "peak"]; r["hook_errors"] = [q["what"] for q in rows if q["kind"] == "error"][:3]
            with open(OUT / "results.jsonl", "a") as f: f.write(json.dumps(r) + "\n")
            res.append(r); log("FAMILY", tag, fam, "ERROR " + r["error"] if "error" in r else "", r.get("load_s"), json.dumps(r.get("status")), "no_bundle", r["no_bundle"], "timed kernels", len(r["timed"]), "summing", sum("R0_BLOCK" in json.dumps(q) for q in r["timed"]), [q[:2] for q in r["pics"]])
            if p.poll() is not None: raise RuntimeError("the server died")
    except Exception as x: log("SERVER ERROR", tag, repr(x)[:900])
    finally:
        if p is not None:
            with contextlib.suppress(Exception): os.killpg(p.pid, signal.SIGTERM); p.wait(25)
            with contextlib.suppress(Exception): os.killpg(p.pid, signal.SIGKILL)      # only the group this script started
    log("SERVER", tag, round(time.time() - t), "s"); shutil.rmtree(D, ignore_errors=True); return res
def judge():
    R = [json.loads(l) for l in open(OUT / "results.jsonl")] if (OUT / "results.jsonl").exists() else []; V = {}
    for fam in F:
        X = [r for r in R if r["fam"] == fam and not r.get("peak") and r.get("ok") and len(r["pics"]) > 2]
        if not X: continue
        late = 1 if F[fam][0] == "video" or (X[0]["status"] or {}).get("transformer_quant") else 3; o = {}      # 16-bit pictures 1 to 3 are not compiled yet; of the others the first is the one that compiles
        for arm in "mq":
            Y = [r for r in X if r["arm"] == arm]; files = [[q[0] for q in r["pics"][late:]] for r in Y]; flat = [x for f in files for x in f]; ms = [q[1] for r in Y for q in r["pics"][-2:]]; per = [st.median(q[1] for q in r["pics"][-2:]) for r in Y]; picks = {}; gap = {}
            for r in Y:
                for fn, t in r["timed"]:
                    if fn.startswith("triton_poi"): continue      # only kernels that sum
                    s = sorted(t, key=lambda z: z[1]); k = fn; picks.setdefault(k, []).append(json.dumps(s[0][0], sort_keys=True)); gap.setdefault(k, []).append(round(100 * (s[1][1] / s[0][1] - 1), 1) if len(s) > 1 and s[0][1] else None)
            o[arm] = dict(starts=len(Y), pictures=len(flat), files=len(set(flat)), first_two=sorted({q[0] for r in Y for q in r["pics"][:late]}), all_files=sorted(set(flat)), no_empty=[r["tag"] for r in Y if r["bundle"] or "compiled" not in ((r.get("status_end") or {}).get("speed_optims") or [])], timed=[len(r["timed"]) for r in Y], summing=[sum(not q[0].startswith("triton_poi") for q in r["timed"]) for r in Y], lists=[[q[0][:5] for q in r["pics"]] for r in Y], per_start_s=per, later_s=round(st.median(per), 3) if per else None, first_s=[r["pics"][late][1] for r in Y if len(r["pics"]) > late], changes={k: [len(set(v)), gap[k]] for k, v in picks.items()})
        m, q = o["m"], o["q"]; void = not m["starts"] or m["no_empty"] or q["no_empty"]; word = "VOID" if void else "NO ANSWER, one start" if m["starts"] < 2 else "FAULT" if m["files"] > 1 else "SAME"; cure = "" if not q["starts"] else ("cured" if q["files"] == 1 and all(v[0] == 1 for v in q["changes"].values()) else "NOT CURED") + f", later pictures {100 * (q['later_s'] / m['later_s'] - 1):+.2f} %" if m["later_s"] else ""
        V[fam] = dict(verdict=word, cure=cure, **o); print("VERDICT", fam, word, "|", m["files"], "files of", m["pictures"], "compiled pictures in", m["starts"], "starts | with the entry:", q["files"], "of", q["pictures"], cure, m["lists"], "/", q["lists"], "| kernels (sizes picked, lead of the winner in %):", json.dumps({k[-60:]: v for k, v in m["changes"].items()})[:900], flush=True)
    (OUT / "verdict.json").write_text(json.dumps(V, indent=1))
PLAN = [(a, f"{k}{f[0]}", [f]) for k in (1, 2, 3) for f in F if F[f][1] for a in ("mq" if k % 2 else "qm")] + [(a, k, SMALL) for a, k in (("m", 1), ("q", 1), ("m", 2), ("q", 2), ("m", 3))]      # the real models first
if RADEON: PLAN = [(a, n, SMALL) for a, n in (("m", 1), ("q", 1), ("m", 2), ("q", 2), ("m", 3))]
if REAL: PLAN = [(a, n, [REAL]) for a, n in ((("m", 1), ("q", 1), ("n", 1), ("n", 2), ("q", 2), ("m", 2), ("m", 3), ("q", 3), ("n", 3), ("m", "p"), ("n", "p")) if REAL == "sdxl" else (("m", 1), ("q", 1), ("q", 2), ("m", 2), ("m", 3), ("q", 3)))]
if __name__ == "__main__":
    if sys.argv[1] == "judge": sys.exit(judge())
    only = os.environ.get("ONLY", "").split(",") if os.environ.get("ONLY") else None; OUT.mkdir(parents=True, exist_ok=True)
    for arm, tag, fams in PLAN if not os.environ.get("R52E_PLAN") else json.loads(os.environ["R52E_PLAN"]): 
        fams = [f for f in fams if (not only or f in only) and os.environ.get("PART") in (None, "", "real" if F[f][1] else "small") and (F[f][1] or ((M / f / "model_index.json").exists() and not (M / f / "LEFT_OUT").exists()))]
        if fams and time.time() < END - 90: server(arm, tag, fams)
    judge(); log("DONE")
