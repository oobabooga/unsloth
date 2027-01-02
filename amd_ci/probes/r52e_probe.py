#!/usr/bin/env python3
"""Same prompt and seed, same picture when the compile results are thrown away? Small models with the real layer width, Studio's own server and routes. Everything runs in the base state: both arms are copies of its tree, in turns."""
import argparse, json, os, shutil, subprocess, sys, time
from pathlib import Path
H = Path(__file__).resolve().parent / "r52e"; p = argparse.ArgumentParser(); p.add_argument("--state", required=True); p.add_argument("--checkout", required=True); p.add_argument("--out", required=True); p.add_argument("--max-min", default="70"); p.add_argument("--only", default="all"); a, _ = p.parse_known_args()
def main():
    out = Path(a.out).resolve(); out.parent.mkdir(parents=True, exist_ok=True); r = {"state": a.state}; save = lambda: out.write_text(json.dumps(r, indent=1), encoding="utf-8")
    if a.state != "base": r.update(done=True, note="nothing to run here"); save(); return
    W = Path(os.environ.get("RUNNER_TEMP") or "/tmp") / "r52e"; shutil.rmtree(W, ignore_errors=True); W.mkdir(parents=True); O = out.parent / "r52e"; O.mkdir(exist_ok=True); src = Path(os.path.abspath(a.checkout)); t0 = time.time()
    env = {k: v for k, v in os.environ.items() if "TOKEN" not in k and "API_KEY" not in k}; hf = W / "hf"; env.update(R52E_SET="radeon", R52E_W=str(W), LEAN_OUT=str(O), R52E_PY=sys.executable, MAX_MIN=a.max_min, **({"R52E_PLAN": json.dumps([[x, k, ["sdxl"]] for k, o in ((1, "mqn"), (2, "nqm"), (3, "mqn")) for x in o])} if a.only == "sdxl" else {}), ONLY="" if a.only == "all" else a.only, HF_HOME=str(hf), HF_HUB_CACHE=str(hf / "hub"), HF_XET_CACHE=str(hf / "xet"), HF_ASSETS_CACHE=str(hf / "assets"), HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HUB_DISABLE_PROGRESS_BARS="1", UNSLOTH_IS_PRESENT="1", PYTHONDONTWRITEBYTECODE="1")
    real, _, turn = (a.only[5:] if a.only.startswith("real:") else "").partition("/")      # real:sdxl/nmn = these starts only
    if real:
        sys.path.insert(0, str(H)); import hubpin
        env.pop("R52E_PLAN", None); env.update({"R52E_PLAN": json.dumps([[x, i, [real]] for i, x in enumerate(turn, 1)])} if turn else {}); env.update(R52E_REAL=real, R52E_SET="", ONLY="", HF_ENDPOINT=hubpin.start(), HF_HUB_DISABLE_XET="1"); free = shutil.disk_usage(W).free / 1e9; print(f"DISK free {free:.0f} GB, RAM {os.sysconf('SC_PHYS_PAGES') * os.sysconf('SC_PAGE_SIZE') / 1e9:.0f} GB", flush=True); r["free_gb"] = round(free)
        if free < {"sdxl": 25, "flux.1": 60, "qwen-image": 75}.get(real, 90): r["error"] = "disk"; save(); return
    if real == "r52r": env.pop("R52E_REAL"); env["R52E_PLAN"] = json.dumps([["m", "s1", ["sdxl"]], ["p", "peak", ["sdxl"]], ["m", "k1", ["klein4b"]], ["m", "z1", ["zimage"]]])      # rehearsal of another kit: both trees are the same
    if real == "r52z": env.pop("R52E_REAL"); env["R52E_PLAN"] = json.dumps([[x, k, ["klein4b"]] for x, k in (("m", "m1"), ("z", "m1"), ("z", "m2"), ("m", "m2"), ("m", "b1"), ("z", "b1"), ("z", "n1"), ("m", "n1"), ("z", "b2"), ("m", "b2"))])      # m = whole-model offload, b = balanced (streamed blocks), n = no pause between two pictures
    if real == "r52z" and turn == "s": env["R52E_PLAN"] = json.dumps([[x, k, [f]] for x, k, f in (("m", "m1", "sdxl"), ("m", "w1", "sdxl"), ("z", "m1", "sdxl"), ("z", "w1", "sdxl"), ("z", "n1", "sdxl"), ("m", "n1", "sdxl"), ("m", "g1", "klein4b"), ("z", "g1", "klein4b"))])      # g = blocks streamed
    if real == "r52z" and turn == "w": env["R52E_PLAN"] = json.dumps([[x, k, ["klein4b"]] for x, k in (("m", "m1"), ("m", "w1"), ("z", "m1"), ("z", "w1"), ("z", "w1"), ("m", "w1"))])      # w = a start with the saved results of m1
    def run(*x):
        q = subprocess.Popen([sys.executable, "-u", *map(str, x)], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace"); t = []
        for l in q.stdout: print(l[:900], end="", flush=True); t.append(l[:3000])
        r.setdefault("log", []).extend(t[-120:]); save(); return q.wait()
    for m in ("m", "z") if real == "r52z" else ("m", "p") if real == "r52r" else ("m", "q", "n") if a.only.startswith(("sdxl", "real:sdxl")) else ("m", "q"):
        for d in ("studio", "unsloth"): shutil.copytree(src / d, W / f"tree_{m}" / d, symlinks=True, ignore=shutil.ignore_patterns("node_modules", "__pycache__", "frontend"))
        if real == "r52z":      # both arms: the whole-model offload of a 16 GB card, when asked for; z: the one condition of the repair
            C = W / f"tree_{m}/studio/backend/core/inference"; E = [("diffusion_memory.py", "    single_card = MemoryPlan(\n", "    _z = __import__('os').environ.get('R52Z_MODEL')\n    if _z:\n        policy, tile, any_offload, stream_text_encoders, stream_transformer = (OFFLOAD_MODEL, True, True, False, True) if _z == 'model' else (OFFLOAD_GROUP, False, True, False, True)\n    single_card = MemoryPlan(\n")] + ([("diffusion_bg_compile.py", '(backend == "rocm" and (denoiser_hooked or not rocm_enabled()))', '(backend == "rocm" and not rocm_enabled())')] if m == "z" else [])
            for n, x, y in E:
                s = (C / n).read_text(); assert s.count(x) == 1, n; (C / n).write_text(s.replace(x, y))
            continue
        if real == "r52r": continue
        if run(H / "arms_n.py", W / f"tree_{m}", m, *(["all"] if m == "q" else [])): r["error"] = "arms"; save(); return
    if "o" in turn:      # o = main, but the whole-model offload a 16 GB card gets (with its tiled decoder)
        shutil.copytree(W / "tree_m", W / "tree_o", symlinks=True); f = W / "tree_o/studio/backend/core/inference/diffusion_memory.py"; x = f.read_text(); k = "    single_card = MemoryPlan(\n"
        if x.count(k) != 1: r["error"] = "offload arm"; save(); return
        f.write_text(x.replace(k, "    policy, tile, any_offload, stream_text_encoders, stream_transformer = OFFLOAD_MODEL, True, True, False, True\n" + k))
    if not real: shutil.copytree(H / "cfg", W / "models")
    for x in (("tour_r.py" if real == "r52r" else "tour_z.py" if real == "r52z" else "tour.py", "plan"),) if real else (("toks.py", W / "models"), ("fill.py", W / "tree_m", W / "models"), ("tour.py", "plan")):
        if run(H / x[0], *x[1:]): r["error"] = x[0]; save(); return
    v = O / "verdict.json"; r["verdict"] = json.loads(v.read_text()) if v.exists() else None; r["done"] = True; r["minutes"] = round((time.time() - t0) / 60, 1); save()
if __name__ == "__main__":
    try: main()
    finally: shutil.rmtree(Path(os.environ.get("RUNNER_TEMP") or "/tmp") / "r52e", ignore_errors=True)      # real files: never left on the runner
