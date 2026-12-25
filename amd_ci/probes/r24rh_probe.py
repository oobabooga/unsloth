#!/usr/bin/env python3
"""New starts of Studio's real server: does the first INT8 image load end? Plan, words separated by commas: ARM-MODE-N
ARM  m main, f main + the fix, t main + the page's early checks, u both
MODE n0 n3 n10: Load 0, 3, 10 s after the server answers, Images page never opened; p0 p3 p10: that long after the page opened
       "d4" behind it: the import of bitsandbytes is held back 0.4 s, as a slower disk would
       "x" behind it: the build threads and the load of bitsandbytes' library wait for each other first (see meet())
MODEL z Z-Image-Turbo, k3 FLUX.3 klein, q Qwen-Image-2.1 as Auto loads them; k2 FLUX.2 klein 4B, INT8 chosen, INT8 multiply switched on
Every start gets a new Studio home; the model is on disk (the first word downloads it and is not counted)."""
import argparse, json, os, shutil, signal, subprocess, sys, time, urllib.error, urllib.request
from pathlib import Path
p = argparse.ArgumentParser(); p.add_argument("--state", required = True); p.add_argument("--checkout", required = True); p.add_argument("--out", required = True); p.add_argument("--plan", default = ""); p.add_argument("--limit-min", type = float, default = 60); p.add_argument("--model", default = "z"); p.add_argument("--quit", type = int, default = 0); p.add_argument("--dry", action = "store_true"); p.add_argument("--port", type = int, default = 18931)
a, _ = p.parse_known_args(); out = Path(a.out).resolve(); out.parent.mkdir(parents = True, exist_ok = True); T0 = time.time(); H = Path(__file__).resolve().parent / "r24rh"; r = {"state": a.state, "runs": []}; WIN = os.name == "nt"; HANG_S = 100 * (1.6 if WIN else 1)
tmp = Path(os.environ.get("RUNNER_TEMP") or os.environ.get("TMPDIR") or "/tmp") / "r24rh"; tmp.mkdir(parents = True, exist_ok = True); save = lambda: out.write_text(json.dumps(r, indent = 1), encoding = "utf-8"); left = lambda: T0 + 60 * a.limit_min - time.time()

BODY, EXTRA = {"kr": ({"model_path": "unsloth/Krea-2-Turbo", "transformer_quant": "int8"}, {}), "z": ({"model_path": "unsloth/Z-Image-Turbo"}, {}), "k3": ({"model_path": "unsloth/flux-3-image-klein"}, {}), "q": ({"model_path": "Qwen/Qwen-Image-2.1"}, {}), "k2": ({"model_path": "unsloth/FLUX.2-klein-4B", "transformer_quant": "int8"}, {"UNSLOTH_NATIVE_INT8_ACT": "1"})}.get(a.model) or ({"model_path": a.model}, {})


def tree(arm):
    """The tree of an arm: the checkout's studio and unsloth folders, patches put in or taken out."""
    d = tmp / f"tree_{arm}"; shutil.rmtree(d, ignore_errors = True); src = Path(os.path.abspath(a.checkout))
    for k in ("studio/backend", "unsloth", "unsloth_cli"):
        if (src / k).is_dir(): shutil.copytree(src / k, d / k, ignore = shutil.ignore_patterns("__pycache__", "node_modules", "tests"))
    find = lambda n: next(H.parent.parent.rglob(n), None) or next(Path.cwd().rglob(n))
    for name, on in (("r24rh_fix.diff", arm in "fu"), ("r24rh_page.diff", arm in "tu")):
        if name == "r24rh_fix.diff" and on: continue  # the head tree holds the fix
        if name == "r24rh_page.diff" and not on: continue
        f = tmp / name; f.write_bytes(find(name).read_bytes().replace(b"\r\n", b"\n"))
        if WIN:
            for x in (d / "studio").rglob("*.py"):
                b = x.read_bytes(); b"\r\n" in b and x.write_bytes(b.replace(b"\r\n", b"\n"))
        q = subprocess.run(["git", "apply", *([] if on else ["-R"]), str(f)], cwd = d, capture_output = True, text = True, env = {**os.environ, "GIT_CEILING_DIRECTORIES": str(tmp)}); assert q.returncode == 0, (arm, name, q.stderr[-600:])
    c = d / "studio/backend/core/inference"; mark = ("def load_card_libraries" in (c / "diffusion_native_w8a8_rdna.py").read_text(encoding = "utf-8"), (c / "page_checks_ahead.py").is_file()); assert mark == (arm in "fu", arm in "tu"), (arm, mark)
    return d


def call(method, path, body = None, token = None, timeout = 30):
    q = urllib.request.Request(f"http://127.0.0.1:{a.port}{path}", method = method, data = None if body is None else json.dumps(body).encode(), headers = {"Content-Type": "application/json", **({"Authorization": f"Bearer {token}"} if token else {})})
    with urllib.request.urlopen(q, timeout = timeout) as f: return json.loads(f.read() or b"null")


def timed(name, x, *args, **kw):
    t = time.time()
    try: v = str(call(*args, **kw))[:300]
    except Exception as e: v = f"{type(e).__name__}: {e} {e.read()[:300] if isinstance(e, urllib.error.HTTPError) else ''}"
    x[name] = [round(time.time() - t, 2), v]


def start(arm, mode, i, d, first):
    word, meet, mode = mode, mode.endswith("x"), mode.rstrip("x")
    tag = f"{arm}_{word}_{i:02d}"; home = tmp / f"home_{tag}"; shutil.rmtree(home, ignore_errors = True); home.mkdir(exist_ok = True); log = out.parent / f"server_{tag}.log"; stacks = out.parent / f"stacks_{tag}.txt"; x = {"tag": tag, "arm": arm, "mode": word, "first": first}
    hf = str(tmp / "hf"); env = {k: v for k, v in os.environ.items() if "TOKEN" not in k and "API_KEY" not in k and k != "VIRTUAL_ENV"}
    env.update(UNSLOTH_STUDIO_HOME = str(home), HF_HOME = hf, HF_HUB_CACHE = hf + "/hub", HF_ENDPOINT = "https://huggingface.co", HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", PYTHONUNBUFFERED = "1", PYTHONUTF8 = "1", AMD_COMGR_CACHE_DIR = str(home / "comgr"), R24RH_HOLD_S = str(int(mode.partition("d")[2] or 0) / 10), R24RH_MEET = "1" if meet else "0", R24RH_LATE_MS = str((0, 2, 5, 10, 20, 40)[i % 6]), **EXTRA, PYTHONPATH = os.pathsep.join([str(d / "studio/backend"), str(d), *filter(None, [os.environ.get("PYTHONPATH")])]))
    with open(log, "w", encoding = "utf-8") as f:
        t = time.time(); q = subprocess.Popen([sys.executable, str(H / "srv_run.py"), str(stacks), str(d / "studio/backend/run.py"), "--api-only", "--host", "127.0.0.1", "--port", str(a.port)], cwd = home, env = env, stdin = subprocess.DEVNULL, stdout = f, stderr = subprocess.STDOUT, start_new_session = not WIN)
        try:
            while True:
                try: call("GET", "/api/health", timeout = 5); break
                except Exception:
                    if q.poll() is not None or time.time() - t > 240: raise RuntimeError("server did not start")
                    time.sleep(0.1)
            x["server_s"] = round(time.time() - t, 2); t1 = time.time(); pw = next(home.rglob(".bootstrap_password")).read_text().strip()
            tok = call("POST", "/api/auth/login", {"username": "unsloth", "password": pw})["access_token"]; tok = call("POST", "/api/auth/change-password", {"current_password": pw, "new_password": "a-long-enough-1"}, tok)["access_token"]
            if mode[0] == "p": timed("page", x, "GET", "/api/inference/images/gallery?limit=50&offset=0", None, tok); t1 = time.time()
            time.sleep(max(0, float(mode[1:].partition("d")[0]) - (time.time() - t1)))
            t = time.time(); timed("load_call", x, "POST", "/api/inference/images/load", BODY, tok, timeout = HANG_S)
            if "HTTP Error" in x["load_call"][1]: raise RuntimeError("load refused: " + x["load_call"][1])
            limit = min(left(), 1200 if first else HANG_S * (0.65 if meet else 1)); phase = None
            while time.time() - t < limit:
                try: g = call("GET", "/api/inference/images/load-progress", None, tok, 10); phase = g.get("phase")
                except Exception as e: g = {"error": f"{type(e).__name__}"}; phase = "no answer"
                if phase in ("ready", "error"): break
                time.sleep(0.2)
            x.update(phase = phase, load_s = round(time.time() - t, 2), hung = phase not in ("ready", "error"), progress = str(g)[:400])
            if phase == "ready" and not first:  # the app's own quit
                t = time.time(); timed("quit_call", x, "POST", "/api/shutdown", {}, tok, 15)
                try: x["quit_rc"] = q.wait(90); x["quit_s"] = round(time.time() - t, 2)
                except subprocess.TimeoutExpired: x["quit_s"] = "still there after 90 s"
            if a.quit and phase == "ready" and not first:  # the quit button of the page
                time.sleep(3); t = time.time(); timed("quit_call", x, "POST", "/api/shutdown", {}, tok, 30)
                try: x["quit_code"] = q.wait(a.quit); x["quit_s"] = round(time.time() - t, 1)
                except subprocess.TimeoutExpired: x["quit_s"] = f"still there after {a.quit} s"
            if x["hung"] and not first and not meet:  # what a user can do about it
                timed("health", x, "GET", "/api/health"); timed("stop", x, "POST", "/api/inference/images/unload", {}, tok, 25); timed("after_stop", x, "GET", "/api/inference/images/load-progress", None, tok, 10); timed("second_load", x, "POST", "/api/inference/images/load", BODY, tok, 25)
                time.sleep(15); timed("after_second", x, "GET", "/api/inference/images/load-progress", None, tok, 10); timed("status", x, "GET", "/api/inference/images/status", None, tok, 10); t = time.time(); q.terminate()
                try: q.wait(25); x["quit_s"] = round(time.time() - t, 1)
                except subprocess.TimeoutExpired: x["quit_s"] = "still there after 25 s"
        except Exception as e: x["error"] = f"{type(e).__name__}: {e}"[:600]
        finally:
            if WIN: subprocess.run(["taskkill", "/T", "/F", "/PID", str(q.pid)], capture_output = True)
            else:
                try: os.killpg(q.pid, signal.SIGKILL)
                except ProcessLookupError: pass
            q.wait()
    shutil.rmtree(home, ignore_errors = True)  # Windows may hold files of it for a while
    text = log.read_text(encoding = "utf-8", errors = "replace"); x["marks"] = {k: k in text for k in ("diffusers prewarmed", "waiting for the background diffusers import", "RDNA kernel parity probe", "runs the RDNA Triton kernels", "hosted int8", "MEET True", "MEET False")}; x["parity"] = next((l[-160:] for l in text.splitlines() if "parity probe on" in l), None)
    if stacks.exists(): x["stuck_in"] = [k for k in ("bitsandbytes/cextension", "build_convrot_hadamard", "_load_library") if k in stacks.read_text(errors = "replace")]
    r["runs"].append(x); save(); print("RUN", json.dumps(x)[:1500], flush = True)


if a.state == "head":
    trees = {}; words = [w.split("-") for w in a.plan.split(",")]; first = True
    for arm, _, _ in words: trees.setdefault(arm, None) or trees.update({arm: tree(arm)})
    if not a.dry: start("f", "n0", 99, trees.get("f") or tree("f"), True)
    for i in range(max(int(n) for *_, n in words)):
        for arm, mode, n in words:
            if i >= int(n): continue
            if left() < 240: r["cut"] = f"no time left at {arm}-{mode} {i}"; save(); break
            start(arm, mode, i, trees[arm], False)
r["min"] = round((time.time() - T0) / 60, 1); save(); print("done", r["min"], "min", flush = True)
