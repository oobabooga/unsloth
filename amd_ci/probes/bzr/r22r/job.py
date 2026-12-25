"""R22r on native Windows (runs on Linux too): FLUX.3 klein INT8, files in RAM, a new process per start; seconds from the load request to the first picture, then two more pictures without a pause, an idle moment, unload.
  job.py            X1 X2 X3 (not counted: caches fill), pM1 pA1 pA2 pM2 (Images page open 15 s before), aM1 aA1 aA2 aM2 (API only), aG1 aS1 (one part alone), mM mA (memory: load, picture, the same model in another memory mode, picture, unload)
  M = both parts off (= main), G = no full garbage collections, S = kept package scan, A = both. The parts are switched inside the process: an UNSLOTH_ variable would make Studio repeat its probes.
  job.py files      only looks whether every file of the model is in the cache and refs/main is in place (exit 0 or 3); a run does the same first. "files get" downloads them one after the other, all from one commit, (for a machine without the model; not for the RTX 5090 PC)
The starts run with HF_HUB_OFFLINE=1: no request, no download, no write to refs/main in a start (side by side downloads can fail there on Windows with "Access is denied"). R22R_ONLINE=1 lifts it.
Env: STUDIO_BACKEND (default tree/studio/backend beside this file; tree = unslothai/unsloth at the commit in PART.md with r22r.patch), W = work folder, R22R_REPO, R22R_STEPS, ARMS. No token, no download when the model is there."""
import contextlib, gc, hashlib, json, logging, os, re, statistics as st, subprocess as sp, sys, threading, time
J = os.path.dirname(os.path.abspath(__file__)); W = os.environ.get("W", J); BK = os.environ.get("STUDIO_BACKEND") or os.path.join(J, "tree", "studio", "backend"); REPO = os.environ.get("R22R_REPO", "black-forest-labs/flux-3-image-klein"); STEPS = int(os.environ.get("R22R_STEPS", 16)); PX = int(os.environ.get("R22R_PX", 1024))

KLEIN = "unsloth/flux-3-image-klein-FP8"; FILES = ["flux-3-image-klein-INT8-ConvRot.safetensors", "flux-3-image-klein-text_encoder-INT8-ConvRot.safetensors", "modular_model_index.json", "transformer/config.json", "vae/config.json", "vae/diffusion_pytorch_model.safetensors"] + ["text_encoder/" + f for f in ("chat_template.json", "config.json", "generation_config.json", "merges.txt", "model.safetensors.index.json", "preprocessor_config.json", "tokenizer.json", "tokenizer_config.json", "video_preprocessor_config.json", "vocab.json")]


def files(get=False):
    if REPO != "black-forest-labs/flux-3-image-klein": print("FILES not looked at,", REPO, flush=True); return 0
    from huggingface_hub import constants, hf_hub_download, try_to_load_from_cache
    ref = os.path.join(constants.HF_HUB_CACHE, "models--" + KLEIN.replace("/", "--"), "refs", "main")
    if get:      # one commit for all files: asked file by file, "main" named two different commits within one download on a runner
        from huggingface_hub import HfApi
        i = HfApi(token=False).model_info(KLEIN); full = set(FILES) <= {s.rfilename for s in i.siblings}; commit = i.sha if full else "affde3246472311c236dbde7257652561ee59858"
        print("COMMIT", commit, "" if full else f"(pinned: the Hub named {i.sha}, which lacks files)", flush=True)
        for f in FILES: hf_hub_download(KLEIN, f, revision=commit, token=False)
        os.makedirs(os.path.dirname(ref), exist_ok=True); open(ref, "w").write(commit)
    sha = open(ref).read().strip() if os.path.isfile(ref) else None
    gone = [f for f in FILES if not isinstance(try_to_load_from_cache(KLEIN, f), str)]; ok = bool(sha) and not gone
    print("FILES", "OK" if ok else "MISSING", len(FILES) - len(gone), "of", len(FILES), "refs/main", sha, "missing", gone, "" if ok else "| nothing was downloaded, leave this part out and send this line", flush=True); return 0 if ok else 3


def arm(name):
    logging.basicConfig(level=logging.INFO, stream=sys.stdout, format="%(asctime)s.%(msecs)03d %(message)s", datefmt="%H:%M:%S"); sys.path.insert(0, BK); sys.path.insert(1, os.path.dirname(os.path.dirname(BK)))
    import psutil, torch      # a running server has imported torch by its first status request
    from core.inference import diffusion_gc_settle as S
    from utils import lean_media_imports as L, torch_warmup as T
    assert hasattr(S, "hold_full_gc") and hasattr(S, "freeze_imports") and hasattr(L, "_keep_package_scan"), "r22r.patch is not in this tree"
    on = {"M": "", "X": "", "G": "g", "S": "s", "A": "gs"}[name.lstrip("pam")[0]]
    if "g" not in on: S.hold_full_gc = lambda: contextlib.nullcontext(); S.freeze_imports = lambda: False
    if "s" not in on: L._keep_package_scan = lambda cache: None
    from core.inference import diffusion as D
    cuda = torch.cuda.is_available(); free = lambda: psutil.virtual_memory().available >> 20; card = lambda: (torch.cuda.mem_get_info()[1] - torch.cuda.mem_get_info()[0]) >> 20 if cuda else 0
    rows, t, where = [], [0.0], ["page"]
    def note(phase, info):
        if phase == "start": t[0] = time.perf_counter()
        else: rows.append((where[0], info["generation"], time.perf_counter() - t[0]))
    gc.callbacks.append(note); low, top, live = [1 << 40], [0], [True]
    def watch():
        while live[0]: low[0] = min(low[0], free()); time.sleep(0.03)
    threading.Thread(target=watch, daemon=True).start(); row = {"run": name, "python": sys.version.split()[0]}
    if name[0] == "p":
        w = time.perf_counter(); T.warm_media_imports_on_page_open(); th = T._media_page_warm_thread; th and th.join(120); time.sleep(max(0, 15 - (time.perf_counter() - w))); row["page_imported"] = "diffusers" in sys.modules
    eng = D.DiffusionBackend()
    def load(**k):
        S._work_begin(); eng.begin_load(REPO, **k); S._work_end(); a = time.perf_counter()
        while True:
            q = eng.load_progress() or {}
            if q.get("error") or q.get("phase") == "error": raise SystemExit("LOAD ERROR %s" % q.get("error"))
            if q.get("phase") == "ready": return
            if time.perf_counter() - a > 900: raise SystemExit("LOAD TIMEOUT")
            time.sleep(0.01)
    def picture(k):      # as the server does it: a POST request, and after every request a look whether the idle collection is due
        S._work_begin(); im = eng.generate(prompt=["A red fox sitting in fresh snow at dawn", "A lighthouse on a cliff in a storm", "A bowl of cherries on a wooden table"][k], width=PX, height=PX, steps=STEPS, guidance=1.0, seed=k + 1)["images"][0]; S._work_end()
        if S.armed(): S.schedule_settle()
        return hashlib.sha256(im.convert("RGB").tobytes()).hexdigest()[:12]
    if name[0] == "m":
        f0, c0, out = free(), card(), []
        for step, fn in (("load", load), ("picture", lambda: picture(0)), ("swap", lambda: load(memory_mode="balanced")), ("picture 2", lambda: picture(1)), ("unload", eng.unload)):
            low[0] = free(); cuda and torch.cuda.reset_peak_memory_stats(); a = time.perf_counter(); fn(); s = time.perf_counter() - a; time.sleep(2); out.append({"step": step, "s": round(s, 2), "peak_mib": torch.cuda.max_memory_reserved() >> 20 if cuda else 0, "card_after": card() - c0, "ram_low": low[0] - f0, "ram_after": free() - f0})
        row["memory"] = out
    else:
        where[0] = "to picture 1"; t0 = time.perf_counter(); load(); row["load_s"] = round(time.perf_counter() - t0, 2); sha = [picture(0)]; row["load_first_s"] = round(time.perf_counter() - t0, 2); row["weights"] = (eng.status() or {}).get("transformer_quant"); more = []
        for k in (1, 2): where[0] = f"picture {k + 1}"; a = time.perf_counter(); sha.append(picture(k)); more.append(round(time.perf_counter() - a, 2))
        where[0] = "idle"; time.sleep(1.5); where[0] = "unload"; a = time.perf_counter(); eng.unload(); row.update(later=more, unload_s=round(time.perf_counter() - a, 2), sha=sha, lowest_free_ram=low[0], peak_mib=torch.cuda.max_memory_reserved() >> 20 if cuda else 0)
        G = {}
        for p, g, s in rows:
            if g == 2: G.setdefault(p, []).append(round(s, 3))
        row["full_collections"] = G; row["young_s"] = round(sum(s for p, g, s in rows if g < 2 and p == "to picture 1"), 2)
    live[0] = False; print("TREE", D.__file__); print("ROW " + json.dumps(row), flush=True); os._exit(0)


if __name__ == "__main__":
    if sys.argv[1:2] == ["arm"]: arm(sys.argv[2])
    if sys.argv[1:2] == ["files"]: sys.exit(files(sys.argv[2:3] == ["get"]))
    if not os.environ.get("R22R_ONLINE") and files(): print("=== R22R_DONE rc 3 ==="); sys.exit(3)
    os.makedirs(os.path.join(W, "out"), exist_ok=True); bad, rows = 0, []
    def one():
        a = time.perf_counter(); n = 0; d = {}
        for i in range(3_000_000): n += i % 7; d[i & 1023] = (i, n)
        json.loads(json.dumps([[i, str(i)] for i in range(200_000)])); return time.perf_counter() - a
    import platform; print("CPU", platform.processor(), "one thread, fixed Python loop", round(min(one() for _ in range(3)), 3), "s", sys.version.split()[0], flush=True)
    try: print(sp.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.used,memory.total", "--format=csv,noheader"], capture_output=True, text=True).stdout, flush=True)
    except OSError: pass
    for name in os.environ.get("ARMS", "X1,X2,X3,pM1,pA1,pA2,pM2,aM1,aA1,aA2,aM2,aG1,aS1,mM,mA").split(","):
        log = os.path.join(W, "out", name + ".log"); env = dict(os.environ, PYTHONUTF8="1", UNSLOTH_STUDIO_HOME=os.path.join(W, "home"), UNSLOTH_DISABLE_AUTO_UPDATES="1", UNSLOTH_DIFFUSION_COMPILE_AFTER_LOAD="0"); env.update({} if os.environ.get("R22R_ONLINE") else {"HF_HUB_OFFLINE": "1"})
        for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HF_HUB_TOKEN", "PYTHONDONTWRITEBYTECODE"): env.pop(k, None)
        try: rc = sp.run([sys.executable, "-u", os.path.abspath(__file__), "arm", name], stdout=open(log, "w", encoding="utf-8"), stderr=sp.STDOUT, env=env, timeout=900 if name == "X1" else 240).returncode
        except sp.TimeoutExpired: rc = "timeout"
        t = open(log, encoding="utf-8", errors="replace").read(); m = re.search(r"^ROW (.*)$", t, re.M); print(m[0] if m else f"NO ROW {name} rc={rc}\n{t[-2500:]}", flush=True)
        if m: rows.append(json.loads(m[1]))
        elif name[0] != "m": bad = 1; break
        else: bad = 5
    for k in ("load_first_s", "load_s"): print("TABLE", k, {a: [r[k] for r in rows if r["run"].startswith(a) and k in r] for a in ("pM", "pA", "aM", "aA", "aG", "aS")}, flush=True)
    for a in "pa":
        v = [[r["load_first_s"] for r in rows if r["run"].startswith(a + x)] for x in "MA"]
        if all(v): print("GAIN", "page open" if a == "p" else "API only", round(st.median(v[0]) - st.median(v[1]), 2), "s", flush=True)
    late = [r["run"] for r in rows if re.match("[pa][GA]", r["run"]) and any(k.startswith("picture") for k in r.get("full_collections", {}))]
    print("SAME PIXELS", len({tuple(r["sha"]) for r in rows if "sha" in r}) == 1, "| a full collection inside a later picture with the change:", late or "none", flush=True); print("=== R22R_DONE rc %d ===" % bad); sys.exit(bad)
