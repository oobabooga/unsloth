"""Ryzen AI Max, Windows, normal Studio starts, LTX-2.5. argv: work dir. (A) 16 bits against INT8 at 960x512, order 16 8 8 16, one warm-up and two clips each. (B) another process holds 20 or 8 GiB of the card: main against the change. (C) if time is left the same pair at 1280x704."""
import json, os, re, secrets, shutil, subprocess, sys, time, urllib.request
from pathlib import Path
HERE = Path(__file__).resolve().parent; W = Path(sys.argv[1]); O = W / "out"; O.mkdir(exist_ok=True); sys.path.insert(0, str(HERE.parent / "diffusion_bench")); from studio_client import StudioClient
T0 = time.time(); END = float(os.environ.get("END_S", 9300)); BASE = "cca1e5b08a29e591ab6d8969414a3762f3d2b7d1"; REPO = "unsloth/LTX-2.5-FP8"; ROWS = []; PORT = [18900]
PROMPTS = ["warm-up: a river in a green valley", "a monarch butterfly opening and closing its wings on a purple flower", "a fishing boat returning to harbour through morning fog"]
def sh(*a): subprocess.run(a, check=True)
M, N = W / "src_main", W / "src_change"
sh("git", "init", "-q", str(M)); sh("git", "-C", str(M), "config", "core.autocrlf", "false"); sh("git", "-C", str(M), "fetch", "-q", "--depth", "1", "https://github.com/unslothai/unsloth", BASE); sh("git", "-C", str(M), "checkout", "-q", "--detach", "FETCH_HEAD"); shutil.copytree(M, N); sh("git", "-C", str(N), "apply", str(HERE / "fix.patch"))
def coldmem(cmd):
    p = subprocess.run([sys.executable, str(HERE / "coldmem.py"), cmd], capture_output=True, text=True, timeout=600); l = [x for x in p.stdout.splitlines() if x.startswith("COLDMEM ")]
    j = json.loads(l[0][8:]) if l else {}; return {k: j.get(k) for k in ("zero_gib", "free_gib", "standby_gib", "purge")}
HOLD = "import sys,time,torch\nb=[]\nfor i in range(int(sys.argv[1])):\n x=torch.empty(2**28,device='cuda');x.fill_(1.0);b.append(x)\ntorch.cuda.synchronize();print('HELD',len(b),flush=True);time.sleep(7200)\n"
def hips(pid):
    import psutil
    out = []
    for p in [psutil.Process(pid), *psutil.Process(pid).children(recursive=True)]:
        try: h = sorted({m.path[-95:] for m in p.memory_maps() if "amdhip" in m.path.lower()}); out += [[p.pid, " ".join(p.cmdline())[-90:], h]] if h else []
        except Exception as x: out.append([p.pid, repr(x)[:80]])
    return out
def arm(name, src, quant, size, clips, level=0, hold=0, allow=False, dl=False, image=None, chat=None):
    r = dict(arm=name, tree=src.name, quant=quant or "auto", size=size, level=level, hold=hold); PORT[0] += 1; port = PORT[0]; home = W / f"home_{len(ROWS)}"; home.mkdir(); sm = O / f"samples_{len(ROWS)}_{name}.jsonl"; log = W / f"server_{len(ROWS)}.log"
    holder = srv = None; pw = "Db-" + secrets.token_urlsafe(16)
    try:
        r["memory"] = coldmem("purge")
        if hold:
            holder = subprocess.Popen([sys.executable, "-c", HOLD, str(hold)], stdout=subprocess.PIPE, text=True); r["held"] = holder.stdout.readline().strip()
        bk = src / "studio" / "backend"; e = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "VIRTUAL_ENV", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")}
        e.update(PYTHONUTF8="1", PYTHONUNBUFFERED="1", UNSLOTH_STUDIO_HOME=str(home), UNSLOTH_STUDIO_PASSWORD=pw, PYTHONPATH=str(bk), HF_HOME=str(W / "hf"), R19W_SAMPLES=str(sm), R19W_LEVEL=str(level))
        if level >= 3: e["UNSLOTH_DIFFUSION_ROCM_WEIGHT_PITCH"] = "0"
        with open(log, "wb") as f: srv = subprocess.Popen([sys.executable, "-u", str(HERE / "server.py"), str(bk / "run.py"), str(port)], cwd=str(home), env=e, stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT)
        url = f"http://127.0.0.1:{port}"
        for _ in range(240):
            try: json.loads(urllib.request.urlopen(url + "/api/health", timeout=3).read()); break
            except Exception: time.sleep(1)
            if srv.poll() is not None: raise RuntimeError("server did not start")
        c = StudioClient(url, password=pw); c.login(); t = time.time(); body = {k: v for k, v in dict(transformer_quant=quant, allow_oversized_load=allow or None).items() if v is not None}
        if chat: r["chat"] = str(c.post("/api/inference/load", {"model_path": chat, "load_in_4bit": False, "max_seq_length": 512}, timeout=900))[:200]; r["hips"] = hips(srv.pid); r["server_has_hip"] = True
        st = {} if chat else c.images_load(image, timeout=2400) if image else c.video_load(REPO, timeout=2400, **body); r["load_s"] = round(time.time() - t, 1); r.update({k: st.get(k) for k in ("transformer_quant", "text_encoder_quant", "offload_policy", "speed_optims")}); r["clips"] = []
        for i in range(clips if image and not dl else 0):
            t = time.time(); g = c.images_generate(PROMPTS[i % 3] + f" {i}", width=size[0], height=size[1], seed=10 + i, batch_size=1); r["clips"].append(dict(s=round(time.time() - t, 3), phase="completed", t0=t, t1=time.time())); (O / f"{len(ROWS)}_{name}_{i}.png").write_bytes(c.images_file(g["images"][0]["id"]))
        for i in range(0 if dl or image or chat else clips):
            t = time.time(); c.video_generate(PROMPTS[i], width=size[0], height=size[1], num_frames=121, fps=24, seed=10 + i); steps = {}
            while True:
                g = c.video_generate_progress()
                if g.get("active") and g.get("phase") == "denoise": steps.setdefault(int(g.get("step") or 0), round(time.time() - t, 2))
                if not g.get("active") and g.get("phase") in ("completed", "failed"): break
                if time.time() - t > 1200: raise TimeoutError("clip")
                time.sleep(0.05)
            r["clips"].append(dict(s=round(time.time() - t, 2), phase=g["phase"], error=str(g.get("error") or "")[:300], t0=t, t1=time.time(), steps=steps))
            if g["phase"] == "failed": break
            try: (O / f"{len(ROWS)}_{name}_{i}.mp4").write_bytes(c.video_file(g["video"]["id"]))
            except Exception as x: r["file_error"] = repr(x)[:200]
        if not chat: r["hips"] = hips(srv.pid)
    except Exception as x: r["error"] = f"{type(x).__name__}: {x}"[:900]
    if srv: time.sleep(3); r["server_alive"] = srv.poll() is None; r["server_exit"] = srv.poll()
    for p in (srv, holder):
        if p: subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True); p.wait(30)
    s = [json.loads(l) for l in sm.read_text().splitlines()] if sm.exists() else []; u = [(x["t"], x["used"]) for x in s if x.get("used") is not None]
    r["hip"] = next((x for x in s if "total" in x), None); r["hook"] = [x for x in s if "error" in x or "wrapped" in x]; r["peak_gib"] = max((x[1] for x in u), default=None); r["last_used"] = [x[1] for x in u[-6:]]
    for k in r.get("clips") or []: k["peak_gib"] = max((x[1] for x in u if k["t0"] <= x[0] <= k["t1"]), default=None)
    t = log.read_text(encoding="utf-8", errors="replace") if log.exists() else ""; keep = [l[:420] for l in t.splitlines() if re.search(r"transformer_quant|memory: |weight_pitch|vae_untiled|launch failure|video\.loaded|unspecified|Fatal|out of memory|ltx25_te|decode", l) and not re.search(r"(?i)passw|token|secret", l)]
    (O / f"log_{len(ROWS)}_{name}.txt").write_text("\n".join(keep), encoding="utf-8"); r["launch_failure"] = "launch failure" in t; r["loaded_line"] = next((l[-120:] for l in keep if "video.loaded" in l), None)
    r["ok"] = not r.get("error") and all(k["phase"] == "completed" for k in r.get("clips") or []) and bool(r.get("server_alive")); r["at_min"] = round((time.time() - T0) / 60, 1); ROWS.append(r); print("R19W", json.dumps(r), flush=True); (O / "rows.json").write_text(json.dumps(ROWS, indent=1)); shutil.rmtree(home, ignore_errors=True); time.sleep(5); return r
S, Q = (960, 512), (1024, 1024); Z = "Tongyi-MAI/Z-Image-Turbo"
# M = main as it is (the HIP of the PC's ROCm SDK), N = with the fix (torch's own)
arm("dl_zimage", N, None, Q, 0, dl=True, image=Z)
for n, src in (("own", N), ("wrong", M), ("wrong", M), ("own", N)): arm("zimage_" + n, src, None, Q, 5, image=Z)
for n, src in (("own", N), ("wrong", M)): arm("chat_" + n, src, None, Q, 0, chat="unsloth/Qwen3-0.6B")
arm("dl_ltx", N, "int8", S, 0, dl=True)
for n, src in (("own", N), ("wrong", M), ("wrong", M), ("own", N)): arm("ltx_" + n, src, "int8", S, 3)
print("R19W DONE", flush=True)
