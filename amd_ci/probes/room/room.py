"""Studio's own image backend with tiles of a set size. Arm A = main + its engine, N = main's Studio + the new engine, B = main + head.diff + the new engine.
PLAN="A:klein:c512a;..." : tag = where the VAE runs (c = card, p = CPU) + the tile the load picks (2048 = whole for every size here) + a letter. Lines "Z ROOM ..."."""
import base64, hashlib, io, json, logging, os, re, signal, subprocess, sys, threading, time, traceback
from pathlib import Path
HERE = Path(__file__).resolve().parent; W = Path(os.environ.get("W") or "/tmp/room").resolve(); W.mkdir(parents=True, exist_ok=True); OUT = Path(os.environ.get("ROOM_OUT") or "room_out").resolve(); OUT.mkdir(parents=True, exist_ok=True); T0 = time.time(); ACC = os.environ.setdefault("ACC", "cuda")
os.environ.setdefault("BASE_SHA", "8b4d2a7405c45999281bcb0ea7534499d39fd14e"); os.environ.update(W=str(W), SHIP=str(HERE), ROOM_OUT=str(OUT), ART=str(OUT / "setup"), HF_HUB_DISABLE_PROGRESS_BARS="1", UNSLOTH_IS_PRESENT="1", UNSLOTH_DISABLE_AUTO_UPDATES="1"); os.environ.setdefault("SYS_SITE", "1" if ACC == "cuda" else "0")
for k, v in (("HF_HOME", "hf"), ("HF_HUB_CACHE", "hf/hub"), ("HF_XET_CACHE", "hf/xet"), ("HF_ASSETS_CACHE", "hf/assets")): os.environ[k] = str(W / v)
M = {"klein": ("unsloth/flux-3-image-klein-GGUF", "flux-3-image-klein-Q4_K_M.gguf", 1.0), "qwen": ("unsloth/Qwen-Image-2.1-GGUF", "qwen-image-2.1-Q4_K_M.gguf", 4.0), "zimage": ("unsloth/Z-Image-Turbo-GGUF", "z-image-turbo-Q4_K_M.gguf", 0.0)}
FOX, ROOM = "a red fox in the snow at sunset, pine trees, detailed fur", "a cosy living room with a green armchair, a bookshelf and a big window, warm light"
def P(*a): print("Z ROOM", f"[{time.time() - T0:5.0f}s]", *a, flush=True)
def smi(what="memory.used"):
    try: return int(subprocess.run(["nvidia-smi", "-i", "0", f"--query-gpu={what}", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20).stdout.split()[0])
    except Exception: return None  # noqa: BLE001
def swap(binary):   # the new engine's files over the installed ones; Studio reads the build's own help
    import tarfile, urllib.request
    f = W / "eng.tar.gz"; u = os.environ["ENG"]
    for i in range(70):
        if f.exists(): break
        try: urllib.request.urlretrieve(u, str(f) + ".p"); os.replace(str(f) + ".p", f)
        except Exception as e: print("engine not there yet", repr(e)[:80], flush=True); time.sleep(30)  # noqa: BLE001
    d = Path(binary).resolve().parent
    if not (d / "swapped").exists():
        for p in d.glob("*.so*"): p.unlink()
        with tarfile.open(f) as t: t.extractall(d, filter="data")
        for n in ("sd-cli", "sd-server"): (d / n).chmod(0o755)
        (d / "swapped").write_text(u)
def one(arm, model, tag):
    new = arm != "A"; tree = W / f"tree_{'A' if arm == 'A' else 'B'}"; os.chdir(tree / "studio/backend"); sys.path.insert(0, os.getcwd()); L = []; os.environ["UNSLOTH_STUDIO_HOME"] = str(W / f"home_{arm}"); where, edge = tag[0], int(re.search(r"\d+", tag)[0])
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
        if ACC == "vulkan": SB._unmeasured_card_free_mib = lambda *a, **k: (60000, 98304)
        if where not in "nf":   # n = Studio picks the tile itself, w = whole decodes
            SA.gpu_vae_tile_size = lambda *a, **k: None if where == "p" else edge
            SA.cpu_vae_tile_size = lambda *a, **k: edge
        b = R.select_and_activate_engine(detect_family(repo), model_kind="gguf", gguf_filename=gguf); assert R.active_engine_name() == "sd_cpp", R._fallback_reason
        if arm == "N":   # the new engine with only the ggml Vulkan library of today's engine
            import shutil
            d = Path(SB.find_sd_server_binary()).resolve().parent; o = [q for q in (W / "home_A").rglob("libggml-vulkan.so") if q.is_file()]; assert len(o) == 1 and (d / "libggml-vulkan.so").exists(), (o, d); t_ = (d / "libggml-vulkan.so").resolve(); a_ = hashlib.sha256(t_.read_bytes()).hexdigest()[:12]; shutil.copyfile(o[0], t_); rec["vk_lib"] = [a_, hashlib.sha256(t_.read_bytes()).hexdigest()[:12]]; (d / "swapped").write_text("vk")
        mode = dict(memory_mode="fast") if where == "f" else {} if ACC == "vulkan" or os.environ.get("MODE") == "auto" else dict(memory_mode=os.environ.get("MODE", "balanced"))
        t = time.time(); R.begin_load_on(b, lambda: b.begin_load(repo, gguf_filename=gguf, model_kind="gguf", **mode)); time.sleep(.2)
        while True:
            pr = b.load_progress(); st = b.status()
            if pr.get("error"): raise RuntimeError(f"load failed: {pr['error']}")
            if st.get("loaded"): break
            time.sleep(.1)
        rec["load_s"] = round(time.time() - t, 1); rec["engine"] = SA._installed_sd_cpp_tag(str(b._native_binary(b._state))); rec["swapped"] = (Path(str(b._native_binary(b._state))).resolve().parent / "swapped").exists(); rec["shared"] = getattr(SA, "sd_cpp_vae_tiles_share_norm", lambda b: None)(str(b._native_binary(b._state))); rec["flags"] = " ".join(b._state.offload_flags); rec["plan"] = [m[:260] for _, m in L if "vae_gpu" in m or "vae_tile" in m]
        G = [(1024, 1024, FOX, 42)] * 3 if edge < 1024 else [(1536, 1536, FOX, 42)] * 2 + [(1536, 640, FOX, 44)] if edge < 2048 else [(1024, 1024, FOX, 42), (1536, 1536, FOX, 42), (1536, 640, FOX, 44)]
        rec["weights_on_device"] = getattr(b._state.server, "weights_on_device", None)
        if where == "f": G = [(1024, 1024, FOX, 42), (1024, 1024, FOX, 4200), (1536, 1536, FOX, 42), (1536, 1536, FOX, 43)]
        if where == "n": G = [(1024, 1024, FOX, 42), (1024, 1024, FOX, 4200), (1536, 1536, FOX, 42), (2048, 2048, FOX, 42)]   # 4200 = a batch of 3 from seed 42
        if where == "w": G = [(2048, 2048, FOX, 42), (1536, 1536, FOX, 42), (2048, 2048, FOX, 43)]
        ref = [base64.b64encode((HERE / "ref.png").read_bytes()).decode()]
        if model == "klein" and where == "c": G += [(1024, 1024, "make it night, with a full moon", 45)] if edge != 1024 else []
        for i, (w, h, pr, seed) in enumerate(G):
            if seed == 4200:
                from core.inference import finished_images as FI
                offers = []; F = FI.FinishedImages(lambda res, idx, s: offers.append((list(idx), round(time.time() - t, 2))) or [{"id": str(q)} for q in idx], None); n0 = len(L); t = time.time()
                with FI.collecting(F): r = b.generate(prompt=pr, width=w, height=h, steps=4, guidance=cfg, seed=42, batch_size=3)
                F.wait(); from PIL import Image; X = [m for _, m in L[n0:]]
                shas = [hashlib.sha256((Image.open(io.BytesIO(base64.b64decode(q.split(",", 1)[-1]))) if isinstance(q, str) else Image.open(io.BytesIO(q)) if isinstance(q, (bytes, bytearray)) else q).convert("RGB").tobytes()).hexdigest()[:12] for q in r["images"]]
                rec["batch"] = dict(wall=round(time.time() - t, 2), offers=offers, shas=shas, samplings=sum("sampling completed" in m for m in X), weight_lines=[m[:200] for m in X if re.search(r"loading tensors|load.*tensors|releas|params backend buffer|offload|loaded .*MB|evict", m, re.I)][:40]); P("BATCH", json.dumps(rec["batch"])[:3000]); continue
            P("render", w, h, seed, "free", smi("memory.free")); n0 = len(L); t = time.time(); r = b.generate(prompt=pr, width=w, height=h, steps=4, guidance=cfg, seed=seed, **(dict(init_image=ref[0], workflow="edit" if getattr(detect_family(repo), "reference_edit", False) else "reference") if seed == 45 else {})); wall = time.time() - t; im = r["images"][0]
            from PIL import Image
            if isinstance(im, str): im = base64.b64decode(im.split(",", 1)[-1])
            if isinstance(im, (bytes, bytearray)): im = Image.open(io.BytesIO(im))
            im = im.convert("RGB"); assert im.size == (w, h), im.size; im.save(OUT / f"{model}_{arm}_{tag}_{w}x{h}_{seed}.png"); X = L[n0:]; x = "\n".join(m for _, m in X)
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
    for q in sorted(OUT.glob("*_[ANB]_*_*x*_*.png")):
        m, arm, tag, px, seed = re.fullmatch(r"([a-z]+)_([ANB])_(\w+)_(\d+x\d+)_(\d+)", q.stem).groups(); r = OUT / f"{m}_B_{tag[0]}2048_{px}_{seed}.png"
        if "2048" in tag and arm == "B" or not r.exists(): continue
        d = np.asarray(Image.open(q)).astype(float) - np.asarray(Image.open(r)).astype(float); h, w = d.shape[:2]; k = d[:h // 32 * 32, :w // 32 * 32].reshape(h // 32, 32, w // 32, 32, 3).mean((1, 3)); e = (d ** 2).mean()
        P("COLOUR", m, tag, arm, px, seed, "PSNR to whole", 99.0 if not e else round(float(10 * np.log10(65025 / e)), 2), "worst 32 px block", round(float(abs(k).max()), 1), "identical", not d.any())
def drive():
    import pinab; pinab.setup(); d = subprocess.run(["git", "-C", str(W / "tree_B"), "diff", "--stat"], capture_output=True, text=True).stdout; P("head arm", d.strip().splitlines()[-1:]); assert "file" in d; py = str(pinab.vpy())
    if ACC == "cuda":
        e = dict(os.environ); pinab.cuda_env(e); os.environ["LD_LIBRARY_PATH"] = e["LD_LIBRARY_PATH"]; P("card", subprocess.run("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader", shell=True, capture_output=True, text=True).stdout.strip())
    R = []
    for item in os.environ["PLAN"].split(";"):
        arm, model, tag = item.split(":"); hold = None; left = None
        if time.time() - T0 > float(os.environ.get("ROOM_BUDGET_MIN", "100")) * 60: P("budget used, not run:", item); continue
        if ACC == "cuda" and left:
            hold = subprocess.Popen([py, "-c", f"import torch,subprocess,time\nx=[torch.zeros(1,device='cuda')]\nf=lambda: int(subprocess.run(['nvidia-smi','-i','0','--query-gpu=memory.free','--format=csv,noheader,nounits'],capture_output=True,text=True).stdout.split()[0])\nx.append(torch.zeros(max(0,f()-{left})<<20,dtype=torch.uint8,device='cuda'))\nprint('free now',f(),flush=True)\ntime.sleep(1e6)"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True); P("holder", hold.stdout.readline().strip())
        lf = OUT / f"run_{model}_{arm}_{tag}.txt"; t = time.time()
        with open(lf, "wb") as f: p = subprocess.Popen([py, str(HERE / "room.py"), "one", arm, model, tag], stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
        try: p.wait(3000)
        except subprocess.TimeoutExpired: p.kill() if os.name == "nt" else os.killpg(p.pid, signal.SIGKILL)
        x = lf.read_text(errors="replace"); r = [json.loads(q[6:]) for q in x.splitlines() if q.startswith("Z REC ")]; r = r[0] if r else dict(arm=arm, model=model, tag=tag, ok=False, error=f"worker ended rc={p.returncode}", tail=x[-2500:])
        r["holder_alive"] = None if hold is None else hold.poll() is None; r["total_s"] = round(time.time() - t)
        if hold: hold.kill(); hold.wait()
        subprocess.run(["taskkill", "/F", "/IM", "sd-server.exe"] if os.name == "nt" else ["pkill", "-9", "-u", str(os.getuid()), "-f", str(W) + ".*sd-server"], capture_output=True); R.append(r); (OUT / "results.json").write_text(json.dumps(R, indent=1)); P("run", json.dumps(r)[:3800])
    P("compared", subprocess.run([py, str(HERE / "room.py"), "compare"], capture_output=True, text=True).stdout)
    P("DONE", {f"{r['arm']}:{r['model']}:{r['tag']}": r["ok"] for r in R}); return 0 if all(r["ok"] for r in R) else 1
if __name__ == "__main__":
    sys.path.insert(0, str(HERE)); m = sys.argv[1] if len(sys.argv) > 1 else "drive"
    if m == "one": one(*sys.argv[2:5])
    elif m == "compare": compare()
    else: sys.exit(drive())
