"""sac3.py: FLUX.2 klein 4B in Studio when Windows refuses the library Triton compiles. One new process per arm; nothing on the PC changes and nothing is installed.
  python sac3.py setup | fetch | run | arm TREE HELPER HOME
setup: trees main (unslothai/unsloth at BASE), pr (+ pr25981.diff), stored (+ stored.diff); the wheel is unpacked into helper/.
Arms, in this order: signed1 (signed helper), python1 (no package: #25981's Python helper), off (no package, main: Triton goes off, what users have now),
  after (same Studio folder as off, now with the signed helper = the update), after_fix (a copy of off's folder, stored.diff), off_fix + back_fix (stored.diff: refused, then the package), python2, signed2.
Where the package is not on the path, the compiled library is refused by Windows itself; if Windows allows it, the script refuses it inside its own process with Windows' words, and the row says so."""
import hashlib, json, logging, os, re, shutil, statistics as st, subprocess as sp, sys, time, types, zipfile
J = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(J, "out"); HOMES = os.path.join(J, "homes"); HELPER = os.path.join(J, "helper"); BASE = "68202c3f13cbb51c103e247a45cfa2256bfb245e"; WHEEL = "unsloth_triton_helper-1.0.0-py3-none-win_amd64.whl"
for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HF_HUB_TOKEN", "GH_TOKEN", "UNSLOTH_TRITON_REFUSED"): os.environ.pop(k, None)
REPO = os.environ.get("REPO", "black-forest-labs/FLUX.2-klein-4B"); PX = int(os.environ.get("PX", 1024)); N = int(os.environ.get("N", 10))   # pictures per arm, the first two are not timed
#        name        tree      package  Studio folder
ARMS = [("signed1", "main", 1, "ref1"), ("python1", "pr", 0, "py1"), ("off", "main", 0, "old"), ("after", "main", 1, "old"), ("after_fix", "stored", 1, "old_copy"), ("off_fix", "stored", 0, "new"), ("back_fix", "stored", 1, "new"), ("python2", "pr", 0, "py2"), ("signed2", "main", 1, "ref2")]
P = ["a neon-lit ramen shop in a rainy Tokyo alley at night, reflections on wet pavement, cinematic", "a chalkboard menu that says \"FRESH COFFEE 2.50\" in neat handwriting, cafe interior, morning light",
     "macro photograph of a honeybee on a sunflower, visible pollen grains, extreme detail", "a red vintage pickup truck parked beside a wheat field, clear blue sky, film photograph"]


def setup():
    g = lambda *a: sp.run(["git", *a], cwd=J, check=True); m = os.path.join(J, "main")
    if not os.path.isdir(os.path.join(m, "studio")):
        g("init", "-q", "main"); g("-C", "main", "config", "core.autocrlf", "false"); g("-C", "main", "sparse-checkout", "set", "studio/backend", "unsloth"); g("-C", "main", "remote", "add", "origin", "https://github.com/unslothai/unsloth")
        g("-C", "main", "fetch", "-q", "--depth", "1", "--filter=blob:none", "origin", BASE); g("-C", "main", "checkout", "-q", "FETCH_HEAD")
    for t, d in (("pr", "pr25981.diff"), ("stored", "stored.diff")):
        shutil.rmtree(os.path.join(J, t), ignore_errors=True); shutil.copytree(m, os.path.join(J, t), ignore=shutil.ignore_patterns(".git")); g("init", "-q", t); g("-C", t, "config", "core.autocrlf", "false")
        g("-C", t, "apply", "--include=studio/backend/core/*", "--include=studio/backend/utils/*", "--include=unsloth/*", os.path.join(J, d)); shutil.rmtree(os.path.join(J, t, ".git"), ignore_errors=True)
    zipfile.ZipFile(os.path.join(J, WHEEL)).extractall(HELPER); import importlib.util as u
    a = [os.path.isfile(os.path.join(J, "pr", "unsloth", "_triton_ctypes_helper.py")), "triton_helper" in open(os.path.join(J, "stored", "studio/backend/core/inference/diffusion_probe_cache.py"), encoding="utf-8").read(), "triton_helper" not in open(os.path.join(m, "studio/backend/core/inference/diffusion_probe_cache.py"), encoding="utf-8").read(), u.find_spec("unsloth_triton_helper") is None]
    print("SETUP", "OK" if all(a) else "BAD", a, "(last: this Python has no unsloth_triton_helper of its own)", flush=True); return 0 if all(a) else 1


def by_path(name, tree, file):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, os.path.join(J, tree, "unsloth", file)); mod = importlib.util.module_from_spec(spec); sys.modules[name] = mod; spec.loader.exec_module(mod); return mod


def stored(home):
    """What this Studio folder keeps about the card: Triton state and helper of each key, verdicts / decisions."""
    f = {}
    for d, _, names in os.walk(home):
        for q in names:
            if q.startswith("diffusion_") and q.endswith(".json"):
                try: x = json.load(open(os.path.join(d, q), encoding="utf-8"))
                except Exception: continue
                if isinstance(x, dict): f[q[10:-5]] = [[k[:6], (v.get("fingerprint") or {}).get("triton"), (v.get("fingerprint") or {}).get("triton_helper"), json.dumps(v.get("verdicts") or v.get("decisions"))[:700]] for k, v in x.items() if isinstance(v, dict)]
    return f


def arm(tree, package, home):
    logging.basicConfig(level=logging.INFO, stream=sys.stdout, format="%(asctime)s.%(msecs)03d %(message)s", datefmt="%H:%M:%S"); sys.path.insert(0, os.path.join(J, tree, "studio", "backend")); package = package == "1"
    from importlib.machinery import ExtensionFileLoader
    real, files = ExtensionFileLoader.create_module, []
    def create(self, spec):      # below Studio's own handling
        if spec.name not in ("cuda_utils", "hip_utils"): return real(self, spec)
        try: m = real(self, spec)
        except ImportError as e: files.append(["refused by Windows", spec.origin, str(e)[:160]]); raise
        if "unsloth_triton_helper" in str(spec.origin): files.append(["signed", spec.origin]); return m
        if package: files.append(["compiled here", spec.origin]); return m
        files.append(["refused by the script", spec.origin]); raise ImportError(f"DLL load failed while importing {spec.name}: An Application Control policy has blocked this file.")
    ExtensionFileLoader.create_module = create
    by_path("_unsloth_windows_refused_libraries", tree, "_windows_refused_libraries.py").install()   # as Studio's main.py
    if tree == "pr": by_path("_unsloth_triton_ctypes_helper", tree, "_triton_ctypes_helper.py")      # an installed Studio finds it beside unsloth
    import torch, triton
    from core import _triton_guard as guard
    from core.inference import diffusion as d
    from core.inference.diffusion_families import default_generation_params as params
    eng = d.DiffusionBackend(); steps, cfg = params(REPO); row = {"torch": torch.__version__, "triton": triton.__version__, "tree": tree, "before": sorted(stored(home))}; t = time.perf_counter(); eng.begin_load(REPO)
    while True:
        p = eng.load_progress() or {}
        if p.get("error") or p.get("phase") == "error": raise SystemExit("LOAD ERROR %s" % p.get("error"))
        if p.get("phase") == "ready": break
        if time.perf_counter() - t > 900: raise SystemExit("LOAD TIMEOUT")
        time.sleep(0.02)
    row["load_s"] = round(time.perf_counter() - t, 2); s = eng.status() or {}; row["status"] = {k: s.get(k) for k in ("dtype", "transformer_quant", "text_encoder_quant", "speed_mode", "offload_policy", "speed_optims", "attention_backend") if k in s}; row["s"], row["hash"] = [], []
    out = os.path.join(OUT, os.environ["ARM"]); os.makedirs(out, exist_ok=True)
    for i in range(N):
        torch.cuda.synchronize(); t = time.perf_counter(); im = eng.generate(prompt=P[i % 4], seed=20261224 + i % 4, width=PX, height=PX, steps=steps, guidance=cfg)["images"][0].convert("RGB"); torch.cuda.synchronize(); row["s"].append(round(time.perf_counter() - t, 3)); row["hash"].append(hashlib.sha256(im.tobytes()).hexdigest()[:12])
        if i < 4: im.save(os.path.join(out, f"p{i}.webp"), quality=90)
    row.update(peak_mib=torch.cuda.max_memory_allocated() >> 20, triton_off=guard.triton_off_reason(), files=files)
    if not row["triton_off"]:
        from triton.runtime import driver; row["launch_is_python"] = not isinstance(driver.active.utils.launch, types.BuiltinFunctionType)
    print("ROW " + json.dumps(row), flush=True); time.sleep(3); print("STORED " + json.dumps(stored(home)), flush=True); os._exit(0)


def fetch():
    from huggingface_hub import snapshot_download, hf_hub_download
    snapshot_download(REPO, allow_patterns=["model_index.json", "scheduler/*", "text_encoder/*", "tokenizer/*", "transformer/*", "vae/*"]); hf_hub_download("unsloth/FLUX.2-klein-4B-FP8", "FLUX.2-klein-4B-INT8-ConvRot.safetensors"); print("FETCHED", flush=True)


def run():
    os.makedirs(OUT, exist_ok=True); shutil.rmtree(HOMES, ignore_errors=True); R, bad = {}, 0; end = time.time() + 60 * float(os.environ.get("BUDGET_MIN", 12)); only = os.environ.get("ARMS", "").split(",")
    for name, tree, package, home in ARMS:
        if only != [""] and name not in only: continue
        if time.time() > end: print("OUT OF TIME before", name, flush=True); bad = 1; break
        h = os.path.join(HOMES, home)
        if home == "old_copy": shutil.copytree(os.path.join(HOMES, "old_after_off"), h)
        os.makedirs(h, exist_ok=True); env = dict(os.environ, ARM=name, PYTHONUTF8="1", UNSLOTH_IS_PRESENT="1", UNSLOTH_STUDIO_HOME=h, UNSLOTH_DISABLE_AUTO_UPDATES="1", TRITON_CACHE_DIR=os.path.join(J, "triton_" + name)); env.pop("PYTHONPATH", None); env.pop("PYTHONDONTWRITEBYTECODE", None)
        if package: env["PYTHONPATH"] = HELPER
        log = os.path.join(OUT, name + ".log"); t = time.time()
        with open(log, "w", encoding="utf-8") as f:
            try: rc = sp.run([sys.executable, "-u", os.path.abspath(__file__), "arm", tree, str(package), h], stdout=f, stderr=sp.STDOUT, env=env, timeout=600).returncode
            except sp.TimeoutExpired: rc = "timeout"
        if name == "off": shutil.copytree(h, os.path.join(HOMES, "old_after_off"))
        x = open(log, encoding="utf-8", errors="replace").read(); m = re.search(r"^ROW (.*)$", x, re.M); print(f"ARM {name} rc={rc} {time.time() - t:.0f} s", flush=True); print(m[0] if m else "NO ROW\n" + x[-3000:], flush=True)
        for q in re.findall(r"^STORED .*$", x, re.M): print(q[:6000], flush=True)
        for q in re.findall(r"^.*(?:Smart App Control|Triton cannot|Triton stays off|Triton builds its helper|without that file).*$", x, re.M)[:5]: print("   ", q[:260], flush=True)
        if m: R[name] = json.loads(m[1])
        else: bad = 1
    if not {"signed1", "signed2"} <= set(R): print("VERDICT VOID: no reference"); print("=== EXIT 1 ==="); return 1
    med = {a: st.median(r["s"][2:]) for a, r in R.items()}; ref = [med["signed1"], med["signed2"]]; H = R["signed1"]["hash"]; kinds = {a: sorted({f[0] for f in r["files"]}) for a, r in R.items()}; q = lambda a: R[a]["status"].get("transformer_quant")
    print("NOISE signed2 / signed1 x%.3f, same pixels %s" % (ref[1] / ref[0], R["signed2"]["hash"] == H))
    for a, r in R.items(): print("SUM %-10s load %.1f s, first %.2f s, later median %.3f s (x%.3f of signed), pixels as signed1 %d of %d, weights %s, Triton %s, launch in Python %s, helper %s" % (a, r["load_s"], r["s"][0], med[a], med[a] / st.mean(ref), sum(x == y for x, y in zip(r["hash"], H)), len(H), q(a), "off" if r["triton_off"] else "on", r.get("launch_is_python"), kinds[a]), flush=True)
    for a, r in R.items():      # did each arm test what it is for
        ok = {"signed": kinds[a] == ["signed"] and not r["triton_off"], "off": bool(r["triton_off"]) and any("refused" in k for k in kinds[a]), "python": not r["triton_off"] and bool(r.get("launch_is_python")) and "signed" not in kinds[a]}["signed" if a[:6] == "signed" or a in ("after", "after_fix", "back_fix") else "off" if a[:3] == "off" else "python"]
        if not ok: print("VOID", a, "did not run as planned", kinds[a], r["triton_off"]); bad = 1
    if {"python1", "python2"} <= set(R):
        x = st.mean([med["python1"], med["python2"]]) / st.mean(ref); same = R["python1"]["hash"] == H == R["python2"]["hash"]; print("VERDICT PYTHON HELPER %s: x%.3f, same pixels %s" % ("PASS" if same and x <= 1.02 else "MISS", x, same))
    for a in ("after", "after_fix", "back_fix"):
        if a in R: x = med[a] / st.mean(ref); same = R[a]["hash"] == H and q(a) == q("signed1"); print("VERDICT STORED %s: %s, x%.3f of a fresh folder, same weights and pixels %s" % (a, "AS FRESH" if same and x <= 1.02 else "OLD RESULTS DECIDE", x, same))
    print("=== EXIT %d ===" % bad); return bad


if __name__ == "__main__":
    w = sys.argv[1] if len(sys.argv) > 1 else "run"
    if w == "arm": arm(*sys.argv[2:5])
    elif w == "fetch": fetch()
    else: sys.exit({"setup": setup, "run": run}[w]())
