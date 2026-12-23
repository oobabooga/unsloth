"""MiniMax-H3 GGUF, Speed Max, through Studio's own native load and render on Vulkan: main (A) against main + the change (B).
Real engine, GPU and weights. Simulated: torch's view of the card (this venv has a CPU torch)."""
import dataclasses, json, os, subprocess, sys, time, traceback
from pathlib import Path
HERE = Path(__file__).resolve().parent; W = Path(os.environ["W"]).resolve(); ART = Path(os.environ["ART"]).resolve(); REPO = "unsloth/MiniMax-H3-GGUF"; DIT = "minimax_h3_fl2va_pruned-Q4_K.gguf"

def one(arm, mode):
    tree = W / f"tree_{arm}"; os.chdir(tree / "studio/backend"); sys.path.insert(0, os.getcwd()); import logging
    L = []; h = logging.Handler(); h.emit = lambda r: L.append(r.getMessage()); logging.getLogger().addHandler(h); logging.getLogger().setLevel(logging.DEBUG)
    from core.inference import video as V, sd_cpp_backend as SB
    rec = dict(arm=arm, mode=mode);
    b = V.VideoBackend(); t = b._device_target(None); rec["torch"] = f"{t.device}/{t.backend}"
    if os.environ.get("SIM", "1") == "1": t = dataclasses.replace(t, device="cuda", backend="rocm", vendor="amd"); b._device_target = lambda ordinal=None: t
    try:
        b.load_pipeline(REPO, gguf_filename=DIT, model_kind="gguf", memory_mode="balanced", speed_mode=mode)
        s = b.status(); st = b._state; rec["load"] = dict(attention=st.attention_backend, speed=st.speed_mode, why=st.resolved["attention_backend"]["reason"], flags=list(st.pipe.offload_flags), device=st.device)
        t0 = time.time(); r = b.generate(prompt="a red fox in the snow", width=int(os.environ.get("PX", "512")), height=288, num_frames=39, steps=2, seed=42); rec["render_s"] = round(time.time() - t0, 1); import hashlib; rec["sha"] = {k: hashlib.sha256(v if isinstance(v, bytes) else v.encode()).hexdigest()[:12] for k, v in r.items() if isinstance(v, (bytes, str)) and len(v) > 2000}; rec["out"] = {k: (len(v) if isinstance(v, (bytes, str)) and len(v) > 200 else v) for k, v in r.items() if isinstance(v, (str, int, float, bytes))}
    except Exception as e: rec["error"] = f"{type(e).__name__}: {str(e)[-900:]}"; rec["trace"] = traceback.format_exc()[-1500:]  # noqa: BLE001
    st = b._state
    if st is not None: rec["after"] = dict(attention=st.attention_backend, speed=st.speed_mode); rec["listed"] = SB.sd_cpp_listed_device(st.pipe.engine.binary)
    rec["log"] = [x[:300] for x in L if ("SageAttention" in x or "h3_native" in x) and "headers" not in x][:14]
    try: b.unload()
    except Exception: pass  # noqa: BLE001
    ART.mkdir(parents=True, exist_ok=True); open(ART / "sage.jsonl", "a").write(json.dumps(rec, default=str) + "\n"); print("REC", json.dumps(rec, default=str), flush=True); os._exit(0)

if __name__ == "__main__":
    if sys.argv[1] == "one": one(*sys.argv[2:])
    import pinab as P
    P.setup()
    env = {k: v for k, v in os.environ.items() if not any(s in k.upper() for s in ("TOKEN", "SECRET", "PASSWORD"))}; bad = 0
    env.update(HF_HOME=str(W / "hf"), HF_HUB_CACHE=str(W / "hf/hub"), HF_XET_CACHE=str(W / "hf/xet"), HF_ASSETS_CACHE=str(W / "hf/assets"), UNSLOTH_IS_PRESENT="1", UNSLOTH_STUDIO_HOME=str(W / "home"), PYTHONUTF8="1", UNSLOTH_DISABLE_AUTO_UPDATES="1")
    for arm, mode in (("A", "max"), ("B", "max"), ("A", "default")):
        p = subprocess.run([str(P.vpy()), "-u", str(Path(__file__).resolve()), "one", arm, mode], env=env, capture_output=True, text=True, errors="replace"); x = [l for l in p.stdout.splitlines() if l.startswith("REC ")]
        print(x[-1][:3500] if x else f"NO REC rc={p.returncode} {p.stdout[-800:]} {p.stderr[-2500:]}", flush=True); bad += not x
    sys.exit(bad)
