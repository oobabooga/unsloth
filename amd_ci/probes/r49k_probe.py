#!/usr/bin/env python3
"""Where the commit memory (RAM + page file) of Windows goes while Studio loads, draws with and ejects an image model on a Ryzen AI Max chip. A plan is a list of steps, comma separated:
load:KEY, pic, eject, vload:KEY, clip, veject, wait:SECONDS; tree:base for main; env:NAME=VALUE for that server; free:MIB = another program leaves that much commit; job:MIB = a hard limit for Studio and its card memory; "/" starts a new server."""
import argparse, hashlib, io, json, os, re, secrets, socket, subprocess, sys, threading, time
from pathlib import Path
H = Path(__file__).resolve().parent / "r49k"; sys.path.insert(0, str(H)); import regions, winmem
p = argparse.ArgumentParser(); p.add_argument("--state", required = True); p.add_argument("--checkout", required = True); p.add_argument("--out", required = True); p.add_argument("--plan", default = "load:Z,pic,eject,load:Z,pic,eject")
a, _ = p.parse_known_args(); out = Path(a.out).resolve(); T0 = time.time(); r = {"state": a.state, "servers": [], "host": {}}; tmp = Path(os.environ.get("RUNNER_TEMP") or "/tmp") / "r49k"; home = tmp / "home"; home.mkdir(parents = True, exist_ok = True); pw = "r49k-" + secrets.token_hex(8); fresh = [True]
save = lambda: out.write_text(json.dumps(r, indent = 1), encoding = "utf-8")
env = {k: v for k, v in os.environ.items() if "TOKEN" not in k and "API_KEY" not in k}
env.update(HF_HOME = str(tmp / "hf"), HF_HUB_CACHE = str(tmp / "hf/hub"), HF_XET_CACHE = str(tmp / "hf/xet"), HF_ASSETS_CACHE = str(tmp / "hf/assets"), HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", PYTHONUNBUFFERED = "1", PYTHONUTF8 = "1", UNSLOTH_DISABLE_AUTO_UPDATES = "1", UNSLOTH_STUDIO_HOME = str(home))
M = {"Z": (dict(model_path = "Tongyi-MAI/Z-Image-Turbo"), 8), "Z16": (dict(model_path = "Tongyi-MAI/Z-Image-Turbo", transformer_quant = "none"), 8), "K": (dict(model_path = "black-forest-labs/FLUX.2-klein-4B"), 4), "Q": (dict(model_path = "Qwen/Qwen-Image-2.1"), 10), "T": (dict(model_path = "Qwen/Qwen-Image-2.1-Turbo"), 8), "W": (dict(model_path = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"), 4)}
PROMPT = "A red vintage bicycle leaning on a brick wall, morning sun, photo."
KEEP = re.compile(r"diffusion|torch|compile|unload|prewarm|prefetch|Traceback|Error|memory", re.I)


class Watch(threading.Thread):
    def __init__(s, pid): super().__init__(daemon = True); s.pid, s.on, s.rows, s.scans = pid, True, [], []; s.start(); threading.Thread(target = s.scan, daemon = True).start()
    def run(s):
        import psutil
        q = psutil.Process(s.pid)
        while s.on:
            try:
                m = winmem.mem(); kids = [(k.pid, getattr(k.memory_info(), "private", k.memory_info().rss) >> 20) for k in q.children(recursive = True)]; i = q.memory_info()
                s.rows.append([round(time.time(), 2), m[0], m[2], m[3], getattr(i, "private", i.rss) >> 20, i.rss >> 20, len(kids), sum(k[1] for k in kids)])
            except Exception as e: s.rows.append([round(time.time(), 2), repr(e)[:80]])
            time.sleep(0.2)
    def target(s):
        """The server itself: a venv's python.exe only starts it."""
        import psutil
        q = psutil.Process(s.pid); return max([q, *q.children(recursive = True)], key = lambda k: getattr(k.memory_info(), "private", 0)).pid
    def scan(s):
        while s.on:
            t = time.time()
            try: v = regions.scan(s.target()); v["t"] = round(t, 2); v["took"] = round(time.time() - t, 2); s.scans.append(v)
            except Exception as e: s.scans.append({"t": round(t, 2), "error": repr(e)[:120]})
            time.sleep(0.7)


def now(w):
    """One reading after the dust has settled: the lowest commit of two seconds."""
    time.sleep(2); q = [x for x in w.rows if len(x) > 4 and x[0] > time.time() - 2]; b = min(q, key = lambda x: x[2]); z = {k: v for k, v in (w.scans[-1] if w.scans else {}).items() if k not in ("big", "t", "took")}
    return dict(ram_free = b[1], commit_used = b[2], commit_limit = b[3], server_private = b[4], children = b[6], children_private = b[7], **{"view_" + k: v for k, v in z.items()})


def serve(n, steps):
    from studio_client import StudioClient
    tree = Path(os.path.abspath(a.checkout)); which = "base" if "tree:base" in steps else "head"; steps = [q for q in steps if not q.startswith("tree:")]; be = (tree.parent / "base" if which == "base" else tree) / "studio" / "backend"; lp = tmp / f"server_{n}.log"; tl = out.with_name(f"torch_{n}.jsonl"); x = {"n": n, "tree": which, "cache_rule": "_apu_only" in (be / "utils/rocm_pal_env.py").read_text(encoding = "utf-8"), "steps": [], "before": winmem.mem()}; r["servers"].append(x)
    with socket.socket() as s: s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    own = dict(q.partition(":")[2].split("=", 1) for q in steps if q.startswith("env:")); steps = [q for q in steps if not q.startswith("env:")]; x["env"] = own
    hold = next((q[5:] for q in steps if q.startswith("free:")), None); steps = [q for q in steps if not q.startswith("free:")]; holder = None; lim = next((q[4:] for q in steps if q.startswith("job:")), None); steps = [q for q in steps if not q.startswith("job:")]; job = None
    if lim: import joblimit; job = joblimit.Job(int(lim)); x["job_limit"] = int(lim)
    if hold:
        holder = subprocess.Popen([sys.executable, str(H / "commit_hold.py"), "--free", hold], stdout = subprocess.PIPE, text = True); x["hold"] = holder.stdout.readline().strip(); print("HOLD", x["hold"], flush = True)
    e = dict(env, **own, PYTHONPATH = str(be), R49K_TORCH = str(tl), R49K_NUDGE = str(tmp / f"nudge_{n}"), **({"UNSLOTH_STUDIO_PASSWORD": pw} if fresh[0] else {})); fresh[0] = False
    srv = (job.popen if job else subprocess.Popen)([sys.executable, str(H / "measured_server.py"), "run.py", "--api-only", "--host", "127.0.0.1", "--port", str(port)], cwd = be, env = e, stdout = open(lp, "w", encoding = "utf-8"), stderr = subprocess.STDOUT); w = Watch(srv.pid)
    try:
        c = StudioClient(f"http://127.0.0.1:{port}", username = "unsloth", password = pw, timeout = 3000)
        for _ in range(400):
            if srv.poll() is not None: raise RuntimeError(f"server exited {srv.returncode}: " + lp.read_text(errors = "replace")[-800:])
            try: c.health(); break
            except Exception: time.sleep(1)
        c.login(); time.sleep(8); x["started"] = now(w); print("STARTED", x["started"], flush = True); steps_ = 8
        for q in steps:
            k, _, v = q.partition(":"); t = time.time(); d = {"step": q, "t": round(t, 2)}; x["steps"].append(d)
            try:
                if k == "load": kw, steps_ = M[v]; c.images_load(**kw, timeout = 4800, poll = 0.3); z = c.images_status(); d.update({f: z.get(f) for f in ("engine", "device", "dtype", "transformer_quant", "text_encoder_quant", "offload_policy", "speed_mode")})
                elif k == "pic":
                    from PIL import Image
                    b = c.images_file(c.images_generate(PROMPT, timeout = 2400, width = 1024, height = 1024, steps = steps_, seed = 42)["images"][0]["id"]); im = Image.open(io.BytesIO(b)).convert("RGB"); d["px"] = hashlib.sha256(im.tobytes()).hexdigest()[:16]
                    f = out.with_name(f"{a.state}_{d['px']}.jpg"); f.exists() or im.resize((512, 512)).save(f, quality = 85)
                elif k == "vload": kw, _x = M[v]; c.video_load(**kw, timeout = 4800, poll = 0.3); z = c.video_status(); d.update({f: z.get(f) for f in ("engine", "dtype", "transformer_quant", "text_encoder_quant", "offload_policy", "speed_mode")})
                elif k == "clip":
                    import av
                    c.video_generate("A red fox trots through fresh snow in a pine forest at dawn, soft light.", request_id = secrets.token_hex(8), width = 1280, height = 704, num_frames = 49, fps = 24, steps = 4, seed = 21); b = c.video_file(c.video_wait(timeout = 2400, poll = 0.3, progress_timeout = 180)["video"]["id"]); g = hashlib.sha256(); m = 0
                    with av.open(io.BytesIO(b)) as f:
                        for im in f.decode(video = 0): g.update(im.to_ndarray(format = "rgb24").tobytes()); m += 1; last = im.to_image()
                    d["px"] = g.hexdigest()[:16]; d["frames"] = m; f = out.with_name(f"clip_{d['px']}.jpg"); f.exists() or last.save(f, quality = 85)
                elif k == "veject": c.video_unload()
                elif k == "eject": c.images_unload()
                elif k == "wait": time.sleep(float(v))
                elif k == "nudge":
                    f = tmp / f"nudge_{n}"; f.write_text("1"); g = Path(str(f) + ".done")
                    for _ in range(240):
                        if g.exists(): break
                        time.sleep(0.5)
                    time.sleep(0.5); d["nudge"] = json.loads(g.read_text())
            except Exception as ex: d["error"] = str(getattr(ex, "detail", ex))[:900]
            d["s"] = round(time.time() - t, 2); d["after"] = now(w); R = [y for y in w.rows if len(y) > 4 and t <= y[0] <= t + d["s"]]
            if job: d["job_peak"] = job.peak_mib()
            if R: d["commit_peak"] = max(y[2] for y in R); d["ram_low"] = min(y[1] for y in R); S = [z for z in w.scans if t <= z["t"] <= t + d["s"] + 0.5]; d["copy_peak"] = max((z.get("copy", 0) for z in S), default = None)
            print("STEP", json.dumps(d), flush = True); save()
            if srv.poll() is not None: x["died"] = srv.returncode; break
    except Exception as ex: x["error"] = str(getattr(ex, "detail", ex))[:900]; print("SERVER ERROR", x["error"], flush = True)
    finally:
        w.on = False; x["exit_before_stop"] = srv.poll(); time.sleep(0.5)
        if os.name == "nt": subprocess.run(["taskkill", "/F", "/T", "/PID", str(srv.pid)], capture_output = True)
        else: srv.kill()
        srv.wait(60)
        if holder: x["holder_alive"] = holder.poll() is None; holder.kill(); holder.wait()
        time.sleep(5); x["after_stop"] = winmem.mem(); x["columns"] = "t ram_free commit_used commit_limit server_private server_rss children children_private"; out.with_name(f"rows_{n}.json").write_text(json.dumps({"rows": w.rows, "scans": w.scans}), encoding = "utf-8")
        t = lp.read_text(encoding = "utf-8", errors = "replace"); out.with_name(f"server_{n}.txt").write_text("\n".join(l[:900] for l in t.splitlines() if KEEP.search(l) and "assword" not in l and pw not in l)[-400000:], encoding = "utf-8"); save()


if a.state == "head" and a.plan == "heap":
    r["heap"] = []
    for own in ({}, {}, {"MIMALLOC_ABANDONED_PAGE_PURGE": "1"}):
        q = subprocess.run([sys.executable, str(H / "heapkeep.py")], env = dict(env, **own), capture_output = True, text = True); l = [x for x in q.stdout.splitlines() if x.startswith("{")]; v = json.loads(l[-1]) if l else {"env": own, "error": q.stderr[-900:]}
        if "MIMALLOC_VERBOSE" in own: v["verbose"] = q.stderr[:6000]
        r["heap"].append(v); print("HEAP", json.dumps(v)[:1500], flush = True); save()
elif a.state == "head":
    import hubpin; env["HF_ENDPOINT"] = hubpin.start()
    W = winmem.Counters(out.with_name("typeperf.csv")); r["host"] = {"mem": winmem.mem(), "cpus": os.cpu_count()}
    if a.plan.startswith("ways/"):
        r["ways"] = []; a.plan = a.plan[5:]
        for way in ("64 12 0 3 0", "64 12 0 0 0", "64 48 0 3 0", "64 48 0 3 1", "8 200 0 3 0", "32 48 0 3 0", "256 24 0 3 0", "1024 12 0 3 0", "64 48 0.02 3 0", "64 12 0 3 0"):
            q = subprocess.run([sys.executable, str(H / "heapnudge.py"), *way.split()], env = env, capture_output = True, text = True); l = [x for x in q.stdout.splitlines() if x.startswith("{")]; v = json.loads(l[-1]) if l else {"way": way, "error": q.stderr[-900:]}; r["ways"].append(v); print("WAY", json.dumps(v)[:1500], flush = True); save()
    for i, part in enumerate(a.plan.split("/")): serve(i + 1, [q for q in part.split(",") if q])
    W.stop()
save()
