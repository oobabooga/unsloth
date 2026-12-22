# drive.py <port> <outdir> <workdir>: Cosmos3 rows through Unsloth Studio's HTTP API.
#   1 Edge default load + one T2V   2 Nano bf16 memory_mode=fast + one T2V   3 Restyle setup + one 33-frame restyle
# A load error or refusal is the row's answer: record it verbatim and move on.
import io, json, os, subprocess, sys, threading, time, urllib.error, urllib.request, uuid

PORT, O, W = int(sys.argv[1]), sys.argv[2], sys.argv[3]
ROOT = f"http://127.0.0.1:{PORT}"
PROMPT = "A red sports car drives along a coastal road at sunset, cinematic"
T2V = dict(prompt=PROMPT, width=832, height=480, num_frames=53, seed=1234)
ROWS = os.environ.get("ROWS", "1 2 3").split()
tok = None


def log(*a):
    line = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a)
    print(line, flush=True)
    open(f"{O}/drive.txt", "a").write(line + "\n")


def label(s):
    open(f"{W}/label", "w").write(s)


def record(**kv):
    kv["t"] = round(time.time(), 2)
    open(f"{O}/results.jsonl", "a").write(json.dumps(kv) + "\n")


def call(method, path, body=None, timeout=60, raw=False, data=None, ctype="application/json"):
    if body is not None:
        data = json.dumps(body).encode()
    headers = {"Content-Type": ctype}
    if tok:
        headers["Authorization"] = f"Bearer {tok}"
    req = urllib.request.Request(ROOT + path, method=method, data=data, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            out = r.read()
            return r.status, (out if raw else json.loads(out or b"null"))
    except urllib.error.HTTPError as e:
        return e.code, (e.read() or b"")[:4000].decode("utf-8", "replace")
    except Exception as e:
        return None, repr(e)


def login():
    global tok
    t0 = time.time()
    while time.time() - t0 < 900:
        if call("GET", "/api/health", timeout=5)[0] == 200:
            break
        time.sleep(1)
    else:
        log("server never answered /api/health"); sys.exit(1)
    pw = os.environ["PW"]
    s, r = call("POST", "/api/auth/login", {"username": "unsloth", "password": pw})
    if s != 200:
        log("login failed", s, r); sys.exit(1)
    tok = r["access_token"]
    if r.get("must_change_password"):
        s, r = call("POST", "/api/auth/change-password", {"current_password": pw, "new_password": pw + "x2"})
        log("change-password", s)
        if s == 200:
            tok = r["access_token"]
            open(f"{W}/pw2", "w").write(pw + "x2")


class Poll(threading.Thread):
    """Polls one GET endpoint, keeps (t, json) on every change of the watched keys."""

    def __init__(self, path, keys, every=0.5):
        super().__init__(daemon=True)
        self.path, self.keys, self.every = path, keys, every
        self.ev, self.stop = [], threading.Event()

    def run(self):
        last = None
        while not self.stop.is_set():
            s, r = call("GET", self.path, timeout=10)
            if s == 200 and isinstance(r, dict):
                cur = tuple(json.dumps(r.get(k), sort_keys=True)[:400] for k in self.keys)
                if cur != last:
                    self.ev.append((round(time.time(), 2), {k: r.get(k) for k in self.keys}))
                    last = cur
            time.sleep(self.every)

    def end(self, name):
        self.stop.set(); self.join(5)
        open(f"{O}/poll-{name}.json", "w").write(json.dumps(self.ev, indent=0))
        return self.ev


def step_times(ev, key="step"):
    """Seconds between consecutive step values (first step includes warm-up)."""
    pts = []
    for t, r in ev:
        st = r.get(key)
        if isinstance(st, int) and st > 0 and (not pts or st != pts[-1][1]):
            pts.append((t, st))
    deltas = [(b[1], round((b[0] - a[0]) / max(1, b[1] - a[1]), 2)) for a, b in zip(pts, pts[1:])]
    return pts, deltas


def load(row, body, budget):
    label(f"row{row}:load")
    t0 = time.time()
    prog = Poll("/api/inference/video/load-progress", ["phase", "downloaded_bytes", "expected_bytes", "error", "error_code"], 2)
    prog.start()
    s, r = call("POST", "/api/inference/video/load", body, timeout=budget)
    # The POST may return before the load settles; wait on status / load-progress.
    while time.time() - t0 < budget:
        st_s, st = call("GET", "/api/inference/video/status", timeout=30)
        lp_s, lp = call("GET", "/api/inference/video/load-progress", timeout=30)
        if s != 200 or (isinstance(lp, dict) and lp.get("phase") == "error"):
            break
        if isinstance(st, dict) and st.get("loaded") and not (isinstance(lp, dict) and lp.get("phase") in ("downloading", "finalizing")):
            break
        time.sleep(3)
    load_s = round(time.time() - t0, 1)
    ev = prog.end(f"row{row}-load")
    st_s, st = call("GET", "/api/inference/video/status", timeout=30)
    open(f"{O}/row{row}-load.json", "w").write(json.dumps({"request": body, "http": s, "response": r, "status": st, "load_progress": lp}, indent=1, default=str))
    ok = s == 200 and isinstance(st, dict) and bool(st.get("loaded"))
    err = None if ok else (lp.get("error") if isinstance(lp, dict) and lp.get("error") else (r if s != 200 else st))
    dl = max([e[1].get("downloaded_bytes") or 0 for e in ev] or [0])
    res = dict(tag=f"row{row}:load", http=s, ok=ok, load_s=load_s, downloaded_gb=round(dl / 1e9, 2),
               resolved={k: st.get(k) for k in ("repo_id", "family", "device", "dtype", "engine", "memory_mode", "offload_policy", "resident_mib", "speed_mode", "attention_backend", "vae_tiling")} if isinstance(st, dict) else None,
               error=None if ok else str(err)[:3000])
    log(json.dumps(res, default=str)[:3000]); record(**res)
    return ok


def t2v(row, budget):
    label(f"row{row}:gen")
    t0 = time.time()
    s, r = call("POST", "/api/inference/video/generate", T2V, timeout=600)
    if s != 200:
        res = dict(tag=f"row{row}:gen", http=s, error=str(r)[:3000])
        log(json.dumps(res)); record(**res); return
    vid = r.get("video_id")
    path = "/api/inference/video/generate-progress" + (f"?video_id={vid}" if vid else "")
    prog = Poll(path, ["active", "phase", "step", "total", "error", "video"], 0.5)
    prog.start()
    final = None
    while time.time() - t0 < budget:
        ps, p = call("GET", path, timeout=30)
        if ps == 200 and isinstance(p, dict) and not p.get("active") and (p.get("video") or p.get("error")):
            final = p; break
        time.sleep(2)
    if final is None:
        call("POST", "/api/inference/video/generate/cancel", {}, timeout=60)
        log(f"row{row}: generation over its {budget}s budget, cancelled")
    ev = prog.end(f"row{row}-gen")
    wall = round(time.time() - t0, 1)
    pts, deltas = step_times(ev)
    steady = [d for _, d in deltas[1:]] or [d for _, d in deltas]
    phases = {}
    for t, e in ev:
        if e.get("phase") and e["phase"] not in phases:
            phases[e["phase"]] = round(t - t0, 1)
    video = (final or {}).get("video") or {}
    res = dict(tag=f"row{row}:gen", http=s, wall_s=wall, steps_done=pts[-1][1] if pts else 0, total=(final or {}).get("total"),
               s_per_step=round(sum(steady) / len(steady), 2) if steady else None, first_step_at_s=round(pts[0][0] - t0, 1) if pts else None,
               phases_first_seen_s=phases,                error=(final or {}).get("error") if final else f"timeout after {budget}s",
               video={k: video.get(k) for k in ("id", "width", "height", "num_frames", "fps", "duration_s", "steps", "guidance", "memory_mode", "offload_policy", "model")})
    if video.get("url"):
        vs, data = call("GET", video["url"], timeout=300, raw=True)
        if vs == 200:
            open(f"{O}/row{row}-t2v.mp4", "wb").write(data); res["mp4"] = f"row{row}-t2v.mp4"
    log(json.dumps(res, default=str)[:3000]); record(**res)


def unload(row):
    label(f"row{row}:unload")
    s, r = call("POST", "/api/inference/video/unload", {}, timeout=600)
    log(f"row{row} unload {s}"); time.sleep(10)


def screenshot():
    pw = open(f"{W}/pw2").read() if os.path.exists(f"{W}/pw2") else os.environ["PW"]
    py = f"{W}/pw-venv/bin/python"
    if not os.path.exists(py):
        log("screenshot skipped: no playwright venv"); return
    env = dict(os.environ, PLAYWRIGHT_BROWSERS_PATH=f"{W}/ms-playwright", SHOT_PW=pw)
    r = subprocess.run(["timeout", "300", py, os.path.join(os.path.dirname(__file__), "shot.py"), str(PORT), f"{O}/strix_video_page_edge_loaded.png"],
                       env=env, capture_output=True, text=True)
    log("screenshot rc", r.returncode, (r.stdout + r.stderr)[-800:])


def synthetic_frames(n=33, w=832, h=480):
    # A moving car-like silhouette on a horizon: enough edges for the control (canny) frames.
    from PIL import Image, ImageDraw
    out = []
    for i in range(n):
        im = Image.new("RGB", (w, h), (90, 140, 200))
        d = ImageDraw.Draw(im)
        d.rectangle([0, int(h * 0.62), w, h], fill=(60, 60, 60))
        d.line([0, int(h * 0.8), w, int(h * 0.8)], fill=(240, 240, 240), width=4)
        x = 40 + i * 18
        d.rounded_rectangle([x, 250, x + 260, 320], radius=24, fill=(200, 30, 30))
        d.polygon([(x + 60, 250), (x + 110, 205), (x + 190, 205), (x + 230, 250)], fill=(170, 20, 20))
        for cx in (x + 55, x + 205):
            d.ellipse([cx - 28, 296, cx + 28, 352], fill=(20, 20, 20))
        d.ellipse([w - 220, 90 + i, w - 140, 170 + i], fill=(255, 190, 80))
        buf = io.BytesIO(); im.save(buf, "PNG"); out.append(buf.getvalue())
    return out


def multipart(fields, files):
    b = uuid.uuid4().hex
    parts = []
    for k, v in fields.items():
        parts.append(f"--{b}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode())
    for name, fn, data in files:
        parts.append(f"--{b}\r\nContent-Disposition: form-data; name=\"{name}\"; filename=\"{fn}\"\r\nContent-Type: image/png\r\n\r\n".encode() + data + b"\r\n")
    parts.append(f"--{b}--\r\n".encode())
    return b"".join(parts), f"multipart/form-data; boundary={b}"


def restyle():
    label("row3:status")
    s, st = call("GET", "/api/inference/video/restyle/status", timeout=120)
    open(f"{O}/row3-status-before.json", "w").write(json.dumps(st, indent=1, default=str))
    res = dict(tag="row3:status", http=s, status=st)
    log(json.dumps(res, default=str)[:3000]); record(**res)
    if s != 200 or not isinstance(st, dict):
        return
    if not st.get("available"):
        if not st.get("can_setup"):
            record(tag="row3:refused", error=st.get("refusal") or st.get("reason")); log("row3 refused:", st.get("refusal") or st.get("reason")); return
        label("row3:setup")
        t0 = time.time()
        s, r = call("POST", "/api/inference/video/restyle/setup", {}, timeout=300)
        log("row3 setup POST", s, json.dumps(r, default=str)[:1500])
        if s != 200:
            record(tag="row3:setup", http=s, error=str(r)[:3000]); return
        last_phase = None
        while time.time() - t0 < 5400:
            _, st = call("GET", "/api/inference/video/restyle/status", timeout=120)
            sp = (st or {}).get("setup") or {}
            if sp.get("phase") != last_phase:
                log(f"row3 setup phase {sp.get('phase')} at {time.time() - t0:.0f}s", json.dumps(sp, default=str)[:600]); last_phase = sp.get("phase")
            if st.get("available") or (not sp.get("active") and sp.get("phase") in ("error", "cancelled", "done", "failed")):
                break
            time.sleep(10)
        open(f"{O}/row3-status-after-setup.json", "w").write(json.dumps(st, indent=1, default=str))
        res = dict(tag="row3:setup", setup_s=round(time.time() - t0, 1), available=st.get("available"), weights=st.get("weights"),
                   vram_gib=st.get("vram_gib"), setup=st.get("setup"), error=None if st.get("available") else (st.get("setup") or {}).get("error") or st.get("reason"))
        log(json.dumps(res, default=str)[:3000]); record(**res)
        if not st.get("available"):
            return
    label("row3:restyle")
    body, ctype = multipart({"prompt": PROMPT, "seed": "1234"}, [("frames", f"f{i:03d}.png", d) for i, d in enumerate(synthetic_frames())])
    t0 = time.time()
    prog = Poll("/api/inference/video/restyle/progress", ["active", "phase", "step", "total", "eta_seconds", "error"], 0.25)
    prog.start()
    s, r = call("POST", "/api/inference/video/restyle", data=body, ctype=ctype, timeout=600)
    log("row3 restyle POST", s, json.dumps(r, default=str)[:1500])
    final = None
    if s == 200:
        while time.time() - t0 < 5400:
            _, p = call("GET", "/api/inference/video/restyle/progress", timeout=30)
            if isinstance(p, dict) and not p.get("active") and p.get("phase") in ("done", "error", "cancelled"):
                final = p; break
            time.sleep(2)
        if final is None:
            call("POST", "/api/inference/video/restyle/cancel", {}, timeout=60)
    ev = prog.end("row3-restyle")
    pts, deltas = step_times(ev)
    phases = {}
    for t, e in ev:
        if e.get("phase") and e["phase"] not in phases:
            phases[e["phase"]] = round(t - t0, 1)
    res = dict(tag="row3:restyle", http=s, wall_s=round(time.time() - t0, 1), latent_frames_done=pts[-1][1] if pts else 0,
               total=(final or {}).get("total"), phases_first_seen_s=phases, per_latent_frame_s=deltas,
               error=(final or {}).get("error") if final else (str(r)[:3000] if s != 200 else "timeout after 5400s"),
               video=(final or {}).get("video"))
    v = (final or {}).get("video") or {}
    if isinstance(v, dict) and v.get("url"):
        vs, data = call("GET", v["url"], timeout=300, raw=True)
        if vs == 200:
            open(f"{O}/row3-restyle.mp4", "wb").write(data); res["mp4"] = "row3-restyle.mp4"
    log(json.dumps(res, default=str)[:4000]); record(**res)
    call("POST", "/api/inference/video/restyle/unload", {}, timeout=300)


login()
if "1" in ROWS:
    try:
        if load(1, {"model_path": "nvidia/Cosmos3-Edge"}, 3600):
            t2v(1, 2400)
            screenshot()
        unload(1)
    except Exception as e:
        log("row1 crashed", repr(e)); record(tag="row1:crash", error=repr(e))
if "2" in ROWS:
    try:
        if load(2, {"model_path": "nvidia/Cosmos3-Nano", "memory_mode": "fast"}, 5400):
            t2v(2, 3600)
        unload(2)
    except Exception as e:
        log("row2 crashed", repr(e)); record(tag="row2:crash", error=repr(e))
if "3" in ROWS:
    try:
        restyle()
    except Exception as e:
        log("row3 crashed", repr(e)); record(tag="row3:crash", error=repr(e))
label("idle")
