"""Starts Studio from the patched tree, loads MiniMax-H3 video with default settings, renders the clips in clips.json and saves the MP4 files. Correctness only."""
import json, os, re, subprocess, sys, time, urllib.error, urllib.request
TREE, OUT, PORT = sys.argv[1], sys.argv[2], 18925
BE, LOG, API = f"{TREE}/studio/backend", f"{OUT}/server.log", f"http://127.0.0.1:{PORT}/api"
CLIPS = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "clips.json")))
env = dict(os.environ); env.pop("CI", None); srv = subprocess.Popen([sys.executable, "run.py", "--host", "127.0.0.1", "--port", str(PORT), "--api-only"], cwd=BE, env=env, stdout=open(LOG, "w"), stderr=subprocess.STDOUT, start_new_session=True)
open(f"{OUT}/../srv.pid", "w").write(str(srv.pid))
text = lambda: open(LOG, errors="replace").read()
def stop(msg):
    print("REF16_BAD", msg, flush=True); print('\n'.join(l for l in text().splitlines()[-40:] if 'assword' not in l)[-3000:]); srv.kill(); sys.exit(1)
def check():
    if srv.poll() is not None: stop(f"server exited {srv.returncode}")
    t = text()
    for bad in ("H3_REF16 FAULT", "INT8 attention engaged", "FailOnRecompileLimitHit"):
        if bad in t: stop(bad)
KEY = None
def call(path, body=None, raw=False, timeout=600):
    r = urllib.request.Request(API + path, data=None if body is None else json.dumps(body).encode(), headers={"Content-Type": "application/json", **({"Authorization": "Bearer " + KEY} if KEY else {})})
    with urllib.request.urlopen(r, timeout=timeout) as f: b = f.read()
    return b if raw else json.loads(b)
for _ in range(600):
    check()
    try: call("/health"); break
    except Exception: time.sleep(1)
else: stop("no health answer")
p = subprocess.run([sys.executable, "-c", "import sys; sys.path.insert(0, '.')\nfrom auth import storage\nprint('KEY', storage.create_api_key(username=storage.DEFAULT_ADMIN_USERNAME, name='ci')[0])"], cwd=BE, env=env, capture_output=True, text=True)
KEY = next((l.split(" ", 1)[1] for l in p.stdout.splitlines() if l.startswith("KEY ")), None) or stop("no key: " + p.stderr[-800:])
print("::add-mask::" + KEY, flush=True)
t0 = time.time()
try: call("/inference/video/load", {"model_path": "MiniMaxAI/MiniMax-H3", "speed_mode": "default"}, timeout=3600)
except urllib.error.HTTPError as e: stop(f"load refused {e.code} {e.read().decode(errors='replace')[:1500]}")
while True:
    time.sleep(5); check(); st = call("/inference/video/status")
    if st.get("loaded"): break
    pr = call("/inference/video/load-progress")
    if pr.get("error") or pr.get("phase") == "error": stop("load: " + json.dumps(pr)[:1500])
    if time.time() - t0 > 9000: stop("load took over 150 min")
print("LOADED", round(time.time() - t0), "s", json.dumps({k: st.get(k) for k in ("speed_mode", "speed_optims", "transformer_quant", "text_encoder_quant", "attention_backend", "offload_policy", "dtype")}), flush=True)
def render(cid, prompt, seed, steps):
    t = time.time(); body = dict(prompt=prompt, width=864, height=480, num_frames=124, steps=steps, guidance=1.0, seed=seed)
    while True:
        try: vid = call("/inference/video/generate", body)["video_id"]; break
        except urllib.error.HTTPError as e:
            m = e.read().decode(errors="replace")
            if e.code != 409 or time.time() - t > 900: stop(f"generate {e.code} {m[:800]}")
            time.sleep(1)
    while True:
        time.sleep(3); check(); g = call(f"/inference/video/generate-progress?video_id={vid}")
        if g.get("error"): stop("render: " + str(g["error"])[:1500])
        if not g.get("active") and (g.get("video") or g.get("phase") == "completed"): break
        if time.time() - t > 5400: stop("render took over 90 min")
    v = g.get("video") or {}; open(f"{OUT}/{cid}.mp4", "wb").write(call(f"/inference/video/gallery/{vid}/file", raw=True))
    print("CLIP", cid, round(time.time() - t, 1), "s", json.dumps({k: v.get(k) for k in ("width", "height", "num_frames", "steps", "guidance", "flow_shift", "applied_flow_shift", "audio_flow_shift", "seed", "has_audio", "transformer_quant", "text_encoder_quant")}), flush=True)
render("warmup", "a red ball rolling on a wooden floor", 917000003, 2)
for c in CLIPS: render(c["id"], c["prompt"], c["seed"], 20)
t = text(); n = re.findall(r"H3_REF16 (\d+) linears read 16-bit", t); g = re.findall(r"H3_REF16 (\d+) multiplies used a 16-bit weight, (\d+) INT8 kernel calls", t); a = "INT8 attention not engaged" in t
print("REF16_CHECK linears", n, "last count", g[-1:], "16-bit attention", a, flush=True); srv.terminate()
ok = n == ["313"] and g and int(g[-1][0]) >= 5000 and len({x[1] for x in g}) == 1 and a; print("REF16_GOOD" if ok else "REF16_BAD final check", flush=True); sys.exit(0 if ok else 1)
