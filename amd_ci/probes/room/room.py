"""room.py drive | room.py one ARM MODEL TAG : Studio's own image backend on a card with little memory. Arm A = main, B = main + head.diff.
PLAN="B:klein:ref;A:klein:8a;..." : tag 8* / 6* = a card of that size with 700 MiB used by the desktop, ref = as much as there is, *force = a 1536 px tile is forced, so the whole decode of 1536 px cannot fit.
ACC=cuda: a second process really holds the rest of the card. ACC=vulkan (AMD, shared memory): only Studio's reading of the free memory is set.  Lines "Z ROOM ..."."""
import base64, hashlib, io, json, logging, os, re, signal, subprocess, sys, threading, time, traceback
from pathlib import Path
HERE = Path(__file__).resolve().parent; W = Path(os.environ.get("W") or "/tmp/room").resolve(); W.mkdir(parents=True, exist_ok=True); OUT = Path(os.environ.get("ROOM_OUT") or "room_out").resolve(); OUT.mkdir(parents=True, exist_ok=True); T0 = time.time(); ACC = os.environ.setdefault("ACC", "cuda")
os.environ.setdefault("BASE_SHA", "8b4d2a7405c45999281bcb0ea7534499d39fd14e"); os.environ.update(W=str(W), SHIP=str(HERE), ROOM_OUT=str(OUT), ART=str(OUT / "setup"), HF_HUB_DISABLE_PROGRESS_BARS="1", UNSLOTH_IS_PRESENT="1", UNSLOTH_DISABLE_AUTO_UPDATES="1"); os.environ.setdefault("SYS_SITE", "1" if ACC == "cuda" else "0")
for k, v in (("HF_HOME", "hf"), ("HF_HUB_CACHE", "hf/hub"), ("HF_XET_CACHE", "hf/xet"), ("HF_ASSETS_CACHE", "hf/assets")): os.environ[k] = str(W / v)
M = {"klein": ("unsloth/flux-3-image-klein-GGUF", "flux-3-image-klein-Q4_K_M.gguf", 1.0), "zimage": ("unsloth/Z-Image-Turbo-GGUF", "z-image-turbo-Q4_K_M.gguf", 0.0)}
FOX, ROOM = "a red fox in the snow at sunset, pine trees, detailed fur", "a cosy living room with a green armchair, a bookshelf and a big window, warm light"
def P(*a): print("Z ROOM", f"[{time.time() - T0:5.0f}s]", *a, flush=True)
def smi(what="memory.used"):
    try: return int(subprocess.run(["nvidia-smi", "-i", "0", f"--query-gpu={what}", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20).stdout.split()[0])
    except Exception: return None  # noqa: BLE001
def size(tag): return int(re.match(r"\d+", tag)[0]) * 1024 - 700 if tag[0].isdigit() else None
def one(arm, model, tag):
    tree = W / f"tree_{arm}"; os.chdir(tree / "studio/backend"); sys.path.insert(0, os.getcwd()); L = []; os.environ["UNSLOTH_STUDIO_HOME"] = str(W / f"home_{arm}"); free = size(tag)
    class H(logging.Handler):
        def emit(self, r):
            try: L.append((time.time(), r.getMessage()))
            except Exception: pass  # noqa: BLE001
    lg = logging.getLogger("core"); lg.setLevel(logging.DEBUG); lg.addHandler(H()); rec = dict(arm=arm, model=model, tag=tag, free_before=smi("memory.free"), gens=[]); S = []; on = [True]
    def watch():
        while on[0]: S.append((time.time(), smi())); time.sleep(.1)
    if ACC == "cuda": threading.Thread(target=watch, daemon=True).start()
    try:
        from core.inference import diffusion_engine_router as R, sd_cpp_args as SA, sd_cpp_backend as SB
        from core.inference.diffusion_families import detect_family
        assert Path(R.__file__).is_relative_to(tree), R.__file__; repo, gguf, cfg = M[model]
        if ACC == "vulkan": SB._unmeasured_card_free_mib = lambda *a, **k: (free or 60000, 98304)
        if "force" in tag: SA.gpu_vae_tile_size = lambda *a, **k: 1536
        b = R.select_and_activate_engine(detect_family(repo), model_kind="gguf", gguf_filename=gguf); assert R.active_engine_name() == "sd_cpp", R._fallback_reason
        mode = {} if ACC == "vulkan" else dict(memory_mode=os.environ.get("MODE", "balanced"))
        t = time.time(); R.begin_load_on(b, lambda: b.begin_load(repo, gguf_filename=gguf, model_kind="gguf", **mode)); time.sleep(.2)
        while True:
            pr = b.load_progress(); st = b.status()
            if pr.get("error"): raise RuntimeError(f"load failed: {pr['error']}")
            if st.get("loaded"): break
            time.sleep(.1)
        rec["load_s"] = round(time.time() - t, 1); rec["engine"] = SA._installed_sd_cpp_tag(str(b._native_binary(b._state))); rec["flags"] = " ".join(b._state.offload_flags); rec["plan"] = [m[:260] for _, m in L if "vae_gpu" in m or "vae_tile" in m]
        G = [(1536, 1536, FOX, 42), (2048, 1152, ROOM, 43)] if "force" in tag else [(1024, 1024, FOX, 42), (1024, 1024, FOX, 42), (1024, 1024, ROOM, 43), (1536, 640, FOX, 44)]
        for i, (w, h, pr, seed) in enumerate(G):
            n0 = len(L); t = time.time(); r = b.generate(prompt=pr, width=w, height=h, steps=4, guidance=cfg, seed=seed); wall = time.time() - t; im = r["images"][0]
            from PIL import Image
            if isinstance(im, str): im = base64.b64decode(im.split(",", 1)[-1])
            if isinstance(im, (bytes, bytearray)): im = Image.open(io.BytesIO(im))
            im = im.convert("RGB"); assert im.size == (w, h), im.size; im.save(OUT / f"{model}_{arm}_{tag}_{i}.png"); X = L[n0:]; x = "\n".join(m for _, m in X)
            f = lambda q: [float(v) for v in re.findall(q, x)]  # noqa: E731
            a = max([u for u, m in X if "sampling completed" in m] or [0]); z = max([u for u, m in X if "decode_first_stage completed" in m] or [0]); d = [u for q, u in S if a <= q <= z and u is not None]
            rec["gens"].append(dict(i=i, px=f"{w}x{h}", wall=round(wall, 2), sampling=f(r"sampling completed, taking ([\d.]+) ?s"), decode=f(r"decode_first_stage completed, taking ([\d.]+) ?s"), tile=re.findall(r"VAE decode tile size: (\S+)", x), buf=[float(v) for v, on_ in re.findall(r"vae compute buffer size: +([\d.]+) ?MB\(\w+\) on (\w+)", x) if on_ != "CPU" or "--vae-on-cpu" in rec["flags"]],
                                    card_peak_in_decode=max(d) if d else None, card_low_in_decode=min(d) if d else None, card_peak=max([u for q, u in S if q >= t and u is not None] or [0]) or None, retry=[m[:220] for _, m in X if re.search(r"retry|out of memory|alloc\w* .*fail|failed to alloc|smaller tile", m, re.I)][:6], sha=hashlib.sha256(im.tobytes()).hexdigest()[:12]))
        b.unload(); rec["ok"] = True
    except BaseException as e:  # noqa: BLE001
        rec["ok"] = False; rec["error"] = f"{type(e).__name__}: {str(e)[:1500]}"; traceback.print_exc()
    on[0] = False; (OUT / f"{model}_{arm}_{tag}.log").write_text("\n".join(f"{u - T0:.2f} {m}" for u, m in L if "repack tensor" not in m)[-300000:], encoding="utf-8"); print("Z REC", json.dumps(rec), flush=True); os._exit(0)
def compare():
    import numpy as np
    from PIL import Image
    for q in sorted(OUT.glob("*_[AB]_*_*.png")):
        m, arm, tag, i = re.fullmatch(r"([a-z]+)_([AB])_(\w+)_(\d)", q.stem).groups(); r = OUT / f"{m}_B_ref_{i}.png"
        if tag == "ref" or "force" in tag or not r.exists(): continue
        d = np.asarray(Image.open(q)).astype(float) - np.asarray(Image.open(r)).astype(float); h, w = d.shape[:2]; k = d[:h // 32 * 32, :w // 32 * 32].reshape(h // 32, 32, w // 32, 32, 3).mean((1, 3)); e = (d ** 2).mean()
        P("COLOUR", m, tag, arm, "picture", i, "PSNR to whole", 99.0 if not e else round(float(10 * np.log10(65025 / e)), 2), "worst 32 px block", round(float(abs(k).max()), 1), "identical", not d.any())
def drive():
    import pinab; pinab.setup(); d = subprocess.run(["git", "-C", str(W / "tree_B"), "diff", "--stat"], capture_output=True, text=True).stdout; P("head arm", d.strip().splitlines()[-1:]); assert "file" in d; py = str(pinab.vpy())
    if ACC == "cuda":
        e = dict(os.environ); pinab.cuda_env(e); os.environ["LD_LIBRARY_PATH"] = e["LD_LIBRARY_PATH"]; P("card", subprocess.run("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader", shell=True, capture_output=True, text=True).stdout.strip())
    R = []
    for item in os.environ["PLAN"].split(";"):
        arm, model, tag = item.split(":"); hold = None; left = size(tag)
        if time.time() - T0 > float(os.environ.get("ROOM_BUDGET_MIN", "100")) * 60: P("budget used, not run:", item); continue
        if ACC == "cuda" and left:
            hold = subprocess.Popen([py, "-c", f"import torch,subprocess,time\nx=[torch.zeros(1,device='cuda')]\nf=lambda: int(subprocess.run(['nvidia-smi','-i','0','--query-gpu=memory.free','--format=csv,noheader,nounits'],capture_output=True,text=True).stdout.split()[0])\nx.append(torch.zeros(max(0,f()-{left})<<20,dtype=torch.uint8,device='cuda'))\nprint('free now',f(),flush=True)\ntime.sleep(1e6)"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True); P("holder", hold.stdout.readline().strip())
        lf = OUT / f"run_{model}_{arm}_{tag}.txt"; t = time.time()
        with open(lf, "wb") as f: p = subprocess.Popen([py, str(HERE / "room.py"), "one", arm, model, tag], stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
        try: p.wait(1500)
        except subprocess.TimeoutExpired: os.killpg(p.pid, signal.SIGKILL)
        x = lf.read_text(errors="replace"); r = [json.loads(q[6:]) for q in x.splitlines() if q.startswith("Z REC ")]; r = r[0] if r else dict(arm=arm, model=model, tag=tag, ok=False, error=f"worker ended rc={p.returncode}", tail=x[-2500:])
        r["holder_alive"] = None if hold is None else hold.poll() is None; r["total_s"] = round(time.time() - t)
        if hold: hold.kill(); hold.wait()
        subprocess.run(["pkill", "-9", "-u", str(os.getuid()), "-f", str(W) + ".*sd-server"]); R.append(r); (OUT / "results.json").write_text(json.dumps(R, indent=1)); P("run", json.dumps(r)[:3800])
    P("compared", subprocess.run([py, str(HERE / "room.py"), "compare"], capture_output=True, text=True).stdout)
    P("DONE", {f"{r['arm']}:{r['model']}:{r['tag']}": r["ok"] for r in R}); return 0 if all(r["ok"] for r in R) else 1
if __name__ == "__main__":
    sys.path.insert(0, str(HERE)); m = sys.argv[1] if len(sys.argv) > 1 else "drive"
    if m == "one": one(*sys.argv[2:5])
    elif m == "compare": compare()
    else: sys.exit(drive())
