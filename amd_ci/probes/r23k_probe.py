#!/usr/bin/env python3
"""Studio's image and video models on a Ryzen AI Max PC under Windows, over Studio's own HTTP routes, everything on Auto.
--part get: asks Studio's download plans and fetches exactly those files.  --part run: the measurements, without network.  "get,run" (AMD CI only): the rehearsal, both as separate processes.
Arms: M main, P with the patch. z Z-Image-Turbo, q Qwen-Image-2.1, l the LTX-2.5 GGUF, b its 16-bit model, h MiniMax-H3 INT8 with the check of the RAM before its download switched off (i: with the check, only asked), g its GGUF in the native engine. A digit = a load only.
Per step: seconds, lowest free RAM, highest commit and commit limit, the server's private memory, the GPU's own and shared memory. Studio is started and stopped by this script."""
import argparse, hashlib, io, json, os, re, secrets, shutil, socket, subprocess, sys, threading, time
from pathlib import Path
H = Path(__file__).resolve().parent; H = H / "r23k" if (H / "r23k").is_dir() else H; sys.path.insert(0, str(H)); import winmem
E = os.environ; p = argparse.ArgumentParser(); p.add_argument("--state", default = "head"); p.add_argument("--checkout"); p.add_argument("--base"); p.add_argument("--out", default = "out/obs_head.json"); p.add_argument("--part", default = "get,run")
p.add_argument("--arms", default = "Mz,Pz,Mz2,Pz2,Pz3,Mz3,Mh,Ph2"); p.add_argument("--fill", type = int, default = 40); p.add_argument("--limit-from", type = int, default = 60); a, _ = p.parse_known_args()
out = Path(a.out).resolve(); out.parent.mkdir(parents = True, exist_ok = True); T0 = time.time(); LIM = float(E.get("R23K_LIMIT_MIN", "165")); r = {"state": a.state, "part": a.part, "runs": []}; DRY = json.loads(E.get("R23K_DRY") or "null")
tmp = Path(E.get("R23K_TMP") or E.get("RUNNER_TEMP") or "/tmp") / "r23k"; tmp.mkdir(parents = True, exist_ok = True); HOMES = {}
def kept(home):
    """The password this Studio home was made with, None for a new home: setup and run are two processes, and Studio sets a password only once."""
    f = home / "r23k_password.txt"; return f.read_text(encoding = "utf-8").strip() if f.exists() else None
env = {k: v for k, v in E.items() if "TOKEN" not in k and "API_KEY" not in k and k not in ("PYTHONDONTWRITEBYTECODE", "VIRTUAL_ENV") and not k.startswith("UNSLOTH_")}
env.update(HF_HOME = str(tmp / "hf"), HF_HUB_CACHE = str(tmp / "hf/hub"), HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", PYTHONUNBUFFERED = "1", PYTHONUTF8 = "1", UNSLOTH_DISABLE_AUTO_UPDATES = "1")
save = lambda: out.write_text(json.dumps(r, indent = 1), encoding = "utf-8")
disk = lambda: round(shutil.disk_usage(tmp).free / 1e9, 1)
MODELS = {"z": ("images", dict(model_path = "Tongyi-MAI/Z-Image-Turbo")), "q": ("images", dict(model_path = "Qwen/Qwen-Image-2.1")), "l": ("video", dict(model_path = "unsloth/LTX-2.5-GGUF", model_kind = "gguf", gguf_filename = "distilled/ltx-2.5-22b-distilled-UD-Q2_K_XL.gguf")), "b": ("video", dict(model_path = "Lightricks/LTX-2.5-Diffusers")),
          "i": ("video", dict(model_path = "MiniMaxAI/MiniMax-H3")), "h": ("video", dict(model_path = "MiniMaxAI/MiniMax-H3")), "g": ("video", dict(model_path = "unsloth/MiniMax-H3-GGUF", model_kind = "gguf", gguf_filename = "minimax_h3_fl2va_pruned-UD-Q3_K_XL.gguf"))}
if DRY: MODELS = {k: ("images", DRY) for k in MODELS if k in "zq"}
CLIP = {"h": dict(width = 864, height = 480, num_frames = 124, steps = 20), "l": dict(width = 1280, height = 704, num_frames = 121), "b": dict(width = 1280, height = 704, num_frames = 121), "g": dict(width = 864, height = 480, num_frames = 124, steps = 4)}
ASK = ["A small brown teddy bear with a red scarf on a wooden table, studio photo.", "A cozy living room with a green sofa and a tall window, evening light, photo.", "A red vintage bicycle leaning on a brick wall, morning sun, photo."]
KEEP = re.compile(r"fast_upload|card_room|probe|host_ram|unified|triton|compile|miopen|int8|sd_cpp|sd\.cpp|h3_|\.loaded|load_failed|\.memory|safetensors reader|out of memory|OutOfMemory|launch failure|paging file|1455|4551|policy has blocked|Traceback|Error|refus|resident|offload", re.I)
W = winmem.Counters(tmp / "typeperf.log"); err = lambda e: str(getattr(e, "detail", e))[:1500]


def ps(cmd, timeout = 120):
    if not winmem.WIN: return ""
    q = subprocess.run(["powershell", "-NoProfile", "-Command", cmd], capture_output = True, text = True, errors = "replace", timeout = timeout); return (q.stdout + q.stderr[-400:]).strip()


def policy(since):
    """Files that Smart App Control refused since then (Code Integrity log)."""
    t = ps(f"$t=(Get-Date).AddSeconds(-{int(time.time() - since) + 2}); Get-WinEvent -FilterHashtable @{{LogName='Microsoft-Windows-CodeIntegrity/Operational';Id=3033,3076,3077;StartTime=$t}} -ErrorAction SilentlyContinue | ForEach-Object {{ '' + $_.Id + ' ' + ($_.Message -replace '\\s+',' ') }}")
    return sorted({l[:420] for l in t.splitlines() if l.strip()})[:40]


def commit_most():
    """MiB of commit this PC can reach: a page file that Windows manages grows to 3 x RAM, at most an eighth of the volume and what the disk has; a fixed one stays."""
    m = winmem.mem()
    if not winmem.WIN or "True" not in ps("(Get-CimInstance Win32_ComputerSystem).AutomaticManagedPagefile"): return m[3]
    d = shutil.disk_usage(os.environ.get("SystemDrive", "C:") + "\\"); now = m[3] - m[1]; return m[1] + max(now, min(3 * m[1], d.total // 8 >> 20, now + (d.free >> 20) - 20000))


class Watch(threading.Thread):
    """Lowest free RAM, highest commit, the server's memory of every step. Ends the server when the PC has less than 0.6 GB of RAM for 20 s; ``strict`` (MiniMax-H3): less than 4 GB
    of RAM, or less than 4 GB that the page file can still give, for 30 s. Windows keeps only 0.3 to 1.2 GB of commit free while its page file grows, so today's limit is not the measure."""
    def __init__(self, srv, strict = False): super().__init__(daemon = True); self.srv, self.on, self.low, self.guard, self.strict = srv, True, None, False, strict; self.most = commit_most(); self.v = {}; self.start()
    def reset(self): self.v = {}
    def run(self):
        import psutil
        q = psutil.Process(self.srv.pid)
        while self.on:
            try:
                m = winmem.mem(); v = self.v; v.setdefault("available_first", m[0]); v.setdefault("commit_first", m[2]); v.setdefault("limit_first", m[3]); v["min_available"] = min(v.get("min_available", 1 << 30), m[0]); v["commit_max"] = max(v.get("commit_max", 0), m[2])
                v["limit_max"] = max(v.get("limit_max", 0), m[3]); v["min_commit_free"] = min(v.get("min_commit_free", 1 << 30), m[3] - m[2]); room = max(self.most, m[3]) - m[2]; v["min_commit_room"] = min(v.get("min_commit_room", 1 << 30), room); need = 4000 if self.strict else 600
                short = "RAM" if m[0] < need else "page file" if self.strict and winmem.WIN and room < need else None; self.low = (self.low or time.time()) if short else None
                i = [x.memory_info() for x in (q, *q.children(recursive = True))]; v["max_rss"] = max(v.get("max_rss", 0), sum(x.rss for x in i) >> 20); v["max_private"] = max(v.get("max_private", 0), sum(getattr(x, "private", x.vms) for x in i) >> 20)
                if self.low and time.time() - self.low > (30 if self.strict else 20) and not self.guard and winmem.WIN: self.guard = f"STOP RULE: less than {need} MiB of {short} for {30 if self.strict else 20} s; the server was ended"; print(self.guard, flush = True); stop(self.srv)
            except Exception as e: self.v["watch_error"] = repr(e)[:150]
            time.sleep(0.1)


def step(x, w, name, call):
    if (time.time() - T0) / 60 > LIM: x["steps"][name] = {"skipped": "time limit"}; save(); return False
    t = time.time(); v = x["steps"][name] = {}; w.reset(); x["now"] = v
    try: v.update(call() or {})
    except Exception as e: v["error"] = err(e)
    v["s"] = round(time.time() - t, 1); v["mem"] = dict(w.v)
    if winmem.WIN: time.sleep(1.2); v["mem"].update(W.between(t, t + v["s"]))
    if w.guard: v["guard"] = w.guard
    v["server_alive"] = w.srv.poll() is None; print(x["arm"], name, json.dumps(v)[:1700], flush = True); save(); return not v.get("error")


def load(c, kind, m):
    s = getattr(c, kind + "_load")(**m, timeout = 3600, poll = 0.25) or {}
    if kind == "images": s = c.images_status()
    return {k: s.get(k) for k in ("loaded", "engine", "device", "dtype", "gguf_filename", "transformer_quant", "text_encoder_quant", "offload_policy", "attention_backend", "speed_optims", "vae_tiling")}


def pic(c, x, name, prompt, seed = 42):
    from PIL import Image
    side = 256 if DRY else 1024; d = c.images_file(c.images_generate(prompt, timeout = 1800, width = side, height = side, seed = seed, enhance_prompt = False, **({"steps": 2} if DRY else {}))["images"][0]["id"]); im = Image.open(io.BytesIO(d)).convert("RGB")
    out.with_name(f"{x['arm']}_{name}.png").write_bytes(d); return {"px": hashlib.sha256(im.tobytes()).hexdigest()[:16], "size": im.size}


def clip(c, x, name, prompt, k):
    t = time.time(); marks = []; last = None; c.video_generate(prompt, seed = 42, **CLIP[k])
    while True:
        q = c.video_generate_progress(timeout = 300); m = (q.get("phase"), q.get("step"))
        if m != last: marks.append([round(time.time() - t, 1), *m]); last = m
        if not q.get("active") and (q.get("phase") in ("completed", "failed", "cancelled") or q.get("error")): break
        if time.time() - t > 2400: c.video_cancel(); raise RuntimeError(f"clip not finished in 40 min, marks {marks[-3:]}")
        time.sleep(0.5)
    x["now"]["marks"] = marks
    if q.get("phase") != "completed": raise RuntimeError(f"clip {q.get('phase')}: {q.get('error')}")
    d = c.video_file(q["video"]["id"]); out.with_name(f"{x['arm']}_{name}.mp4").write_bytes(d); 
    from studio_client import decode_mp4
    f, fps = decode_mp4(d); return {"sha": hashlib.sha256(d).hexdigest()[:16], "bytes": len(d), "frames": len(f), "frames_sha": hashlib.sha256(f.tobytes()).hexdigest()[:16], "range": [int(f.min()), int(f.max())], "fps": fps}


def body(c, x, w):
    k = x["arm"][1]; kind, m = MODELS[k]; gen = pic if kind == "images" else lambda *q: clip(*q[:4], k); only = len(x["arm"]) > 2; un = getattr(c, kind + "_unload")
    if x["arm"] == a.arms.split(",")[1 if a.arms.startswith("F,") else 0]: step(x, w, "system", lambda: system(c))
    # The page asks this before a load. This part runs without network, so the list of files cannot come (plan_failed); with network, in the setup part, it must.
    step(x, w, "plan_offline", lambda: {q: v if not isinstance(v, str) else v[:900] for q, v in getattr(c, kind + "_download_plan")(**m).items() if q in ("incompatible_reason", "memory_notice", "required_bytes", "total_bytes", "plan_failed")})
    if not step(x, w, "load", lambda: load(c, kind, m)) or k == "i": return
    if only: return
    for n, t in (("1", 0), ("2", 1), ("3", 2)) if kind == "images" else (("1", 0), ("2", 1)):
        if x["arm"][0] == "P" and n != "1" and kind == "video": break
        if not step(x, w, n, lambda: gen(c, x, n, ASK[t])): return
    if k == "h": step(x, w, "load_again", lambda: (un(), time.sleep(3), load(c, kind, m))[2]); return
    if x["arm"][0] == "M" and kind == "images": step(x, w, "load_again", lambda: (un(), time.sleep(2), load(c, kind, m))[2]); step(x, w, "2_again", lambda: gen(c, x, "2_again", ASK[1]))


def system(c):
    for _ in range(90):
        s = c.get("/api/system")
        if (s.get("gpu") or {}).get("devices"): break
        time.sleep(1)
    return {"memory": s.get("memory"), "gpu": s.get("gpu"), **{k: s[k] for k in s if re.search("tier|stream|quant", k)}}


def stop(srv):
    if os.name == "nt": subprocess.run(["taskkill", "/F", "/T", "/PID", str(srv.pid)], capture_output = True)
    else: srv.terminate()
    try: srv.wait(60)
    except Exception: srv.kill()


def check(trees):
    """Before anything is measured: does Studio start and take our password on every home? A home that does not is left behind for a new one, tried once more."""
    for k, be in trees.items():
        for n in (1, 2, 3):
            x = serve(k + "-check" + str(n), be, lambda *_a: None, settle = 0); ok = x.get("signed_in") and not x.get("error")
            if ok: break
            x["repaired"] = n < 3; HOMES["home_" + k] = f"home_{k}_{secrets.token_hex(3)}"; print("REPAIR: Studio did not start or sign in on", k, "-> new home", HOMES["home_" + k], flush = True)
        if not ok: raise RuntimeError("CHECK FAILED: Studio does not start or sign in, nothing was measured")
    r["check_min"] = round((time.time() - T0) / 60, 1); print("CHECK PASS after", r["check_min"], "min", flush = True); save()


def serve(arm, be, do, offline = True, settle = None):
    from studio_client import StudioClient
    if (time.time() - T0) / 60 > LIM: r["runs"].append({"arm": arm, "error": "time limit"}); save(); return r["runs"][-1]
    x = {"arm": arm, "steps": {}, "at_min": round((time.time() - T0) / 60, 1), "disk_free_gb": disk()}; r["runs"].append(x); lp = tmp / f"server_{arm}.log"; t = time.time(); srv = None; h = "home_" + ("P" if arm[0] == "P" else "M"); home = tmp / HOMES.get(h, h); home.mkdir(exist_ok = True); x["home"] = home.name; old = kept(home); pw = old or "r23k-" + secrets.token_hex(8)
    e = dict(env, PYTHONPATH = os.pathsep.join([str(be), *filter(None, [E.get("R23K_PYDEPS")])]), UNSLOTH_STUDIO_HOME = str(home), **({"HF_HUB_OFFLINE": "1"} if offline else {}), **({"UNSLOTH_H3_PRELOAD_HOST_RAM_CHECK": "0"} if arm == "get" or arm[1:2] == "h" else {}), **({} if old else {"UNSLOTH_STUDIO_PASSWORD": pw}), **json.loads(E.get("R23K_ENV") or "{}"))
    try:
        with socket.socket() as s: s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
        srv = subprocess.Popen([sys.executable, "run.py", "--api-only", "--host", "127.0.0.1", "--port", str(port)], cwd = be, env = e, stdout = open(lp, "w", encoding = "utf-8"), stderr = subprocess.STDOUT); w = Watch(srv, arm[1:2] == "h")
        try:
            c = StudioClient(f"http://127.0.0.1:{port}", username = "unsloth", password = pw, timeout = 3600)
            for _ in range(600):
                if srv.poll() is not None: raise RuntimeError(f"server exited {srv.returncode}")
                try: c.health(); break
                except Exception: time.sleep(0.5)
            c.login(); x["signed_in"] = True; x["start_s"] = round(time.time() - t, 1)
            if not old: (home / "r23k_password.txt").write_text(pw, encoding = "utf-8")
            time.sleep(float(E.get("R23K_SETTLE", "15")) if settle is None else settle); do(c, x, w)
        finally: x["server_exit_before_stop"] = srv.poll(); w.on = False; time.sleep(0.5); stop(srv)
    except Exception as ex: x["error"] = err(ex)
    finally:
        x.pop("now", None); x["refused_files"] = policy(t)
        L = [l for l in (lp.read_text(encoding = "utf-8", errors = "replace").splitlines() if lp.exists() else []) if "assword" not in l and pw not in l and "/api/health" not in l and 'progress"' not in l]
        x["events"] = [l[:500] for l in L if KEEP.search(l)][:220]; bad = x.get("error") or any(v.get("error") for v in x["steps"].values())
        if bad: x["log_tail"] = [l[:400] for l in L][-40:]; print("ERROR", arm, x.get("error"), *x["log_tail"][-12:], sep = "\n", flush = True)
        print(arm, "refused files", x["refused_files"], flush = True); save(); time.sleep(6 if settle is None else 1)
    return x


def get(c, x, w):
    """Exactly the files Studio's plans name; the last plan must say 0 bytes left."""
    for k, (kind, m) in MODELS.items():
        if k == "i" or k not in "".join(q[1:2] for q in a.arms.split(",") if len(q) > 1): continue
        def one():
            pl = getattr(c, kind + "_download_plan")(**m); t = time.time(); v = {"required_gb": round(pl["required_bytes"] / 1e9, 2), "missing_gb": round(pl["total_bytes"] / 1e9, 2), "plan_failed": pl.get("plan_failed"), "files": {e["repo_id"]: len(e["files"]) for e in pl["entries"]}}
            if v["plan_failed"]: raise RuntimeError(f"{k}: Studio could not list the files {v}")
            for e in pl["entries"]:
                q = subprocess.run([sys.executable, "-c", "import json,sys; from huggingface_hub import snapshot_download as s; d = json.load(sys.stdin); print(s(d['r'], allow_patterns = d['f'], max_workers = 6))"], input = json.dumps({"r": e["repo_id"], "f": e["files"]}), text = True, capture_output = True, env = env)
                if q.returncode: raise RuntimeError(q.stderr[-700:])
            v["download_s"] = round(time.time() - t, 1); v["left_bytes"] = getattr(c, kind + "_download_plan")(**m)["total_bytes"]; v["disk_free_gb"] = disk()
            if v["left_bytes"]: raise RuntimeError(f"{k}: {v['left_bytes']} bytes still missing {v}")
            return v
        step(x, w, "get_" + k, one)


FACTS = """
import json, sys, time, torch; sys.path.insert(0, sys.argv[1]); from winmem import Counters, mem
C = Counters(sys.argv[2]); G = 1 << 30; keep = []; time.sleep(3)
def say(n, **k):
    time.sleep(2.2); f, t = torch.cuda.mem_get_info(); m = mem(); q = (C.rows() or [(0, {})])[-1][1]
    print("FACT " + json.dumps({"n": n, "hip_free": f >> 20, "hip_total": t >> 20, "ram_available": m[0], "ram_total": m[1], "commit": m[2], "limit": m[3], "own": int(q.get("Dedicated Usage", 0)) >> 20, "shared": int(q.get("Shared Usage", 0)) >> 20, **k}), flush = True)
p = torch.cuda.get_device_properties(0); say("start", props_total = p.total_memory >> 20, integrated = bool(getattr(p, "is_integrated", getattr(p, "integrated", 0))), name = p.name, torch = torch.__version__)
def own_size():
    try:
        import winreg
        root = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, "SOFTWARE\\\\Microsoft\\\\DirectX"); sizes = [0]
        for i in range(winreg.QueryInfoKey(root)[0]):
            try: sizes.append(int(winreg.QueryValueEx(winreg.OpenKey(root, winreg.EnumKey(root, i)), "DedicatedVideoMemory")[0]))
            except OSError: pass
        return max(sizes)
    except Exception: return 0
size, want, held = own_size(), int(sys.argv[3]), 0; print("FACT " + json.dumps({"n": "own memory", "size": size >> 20}), flush = True)
while held < want:   # where the GPU has much memory of its own: never past it, 1 GiB of it stays free
    n = min(8, want - held); q = (C.rows() or [(0, {})])[-1][1]
    if size > 32 * G: n = min(n, int(size - q.get("Dedicated Usage", 0)) // G - 1)
    if n < 1 or (size > 32 * G and not q) or (want > 40 and size <= 32 * G): print("FACT " + json.dumps({"n": f"stopped at {held} GiB: own memory full or not readable"}), flush = True); break
    t = time.time()
    try: keep.append(torch.ones(n * G // 4, device = "cuda")); torch.cuda.synchronize(); held += n
    except Exception as e: print("FACT " + json.dumps({"n": f"{held + n} GiB failed", "error": str(e)[:300]}), flush = True); break
    say(f"{held} GiB on the GPU", s = round(time.time() - t, 2))
print("FACT " + json.dumps({"n": "contents", "right": all(bool((x[:: 1 << 20] == 1).all()) for x in keep)}), flush = True)
keep.clear(); torch.cuda.empty_cache(); say("given back"); C.stop()
"""


LIMIT = """
import json, sys, time, torch; sys.path.insert(0, sys.argv[1]); from winmem import Counters, mem
C = Counters(sys.argv[2]); G = 1 << 30; keep = []; held = 0; start = int(sys.argv[3]); most = (torch.cuda.get_device_properties(0).total_memory >> 30) + 4
while held < most:
    n = min(8, start - held) if held < start else 1; m = mem()
    if m[0] < 5000: print("LIMIT " + json.dumps({"stopped": "less than 5 GB of RAM free", "held_gib": held, "ram_available": m[0]}), flush = True); break
    print("LIMIT " + json.dumps({"next_gib": held + n, "ram_available": m[0], "commit": m[2], "limit": m[3]}), flush = True)
    keep.append(torch.ones(n * G // 4, device = "cuda")); torch.cuda.synchronize(); held += n
    right = all(float(x[:: 1 << 18].sum()) == len(x[:: 1 << 18]) for x in keep); time.sleep(1.2); q = (C.rows() or [(0, {})])[-1][1]
    print("LIMIT " + json.dumps({"ran_gib": held, "right": right, "own": int(q.get("Dedicated Usage", 0)) >> 20, "shared": int(q.get("Shared Usage", 0)) >> 20, "hip_free": torch.cuda.mem_get_info()[0] >> 20}), flush = True)
C.stop()
"""


def limit():
    """How much GPU memory really runs: 1 GiB more at a time, all of it used each time, until the process loses the GPU. Last, in a process of its own."""
    if E.get("R23K_ALLOW_GPU_LOSS") != "1": r["limit"] = {"rc": "not allowed", "rows": [], "end": [], "gpu_after": "not asked"}; save(); return   # never on a PC somebody uses
    (tmp / "limit.py").write_text(LIMIT); o = tmp / "limit.log"; t = time.time()
    with open(o, "w") as f:
        try: rc = subprocess.run([sys.executable, str(tmp / "limit.py"), str(H), str(tmp / "typeperf_limit.log"), str(a.limit_from)], stdout = f, stderr = subprocess.STDOUT, env = env, timeout = 900).returncode
        except subprocess.TimeoutExpired: rc = "timeout"
    if winmem.WIN: subprocess.run(["taskkill", "/F", "/IM", "typeperf.exe"], capture_output = True)
    L = o.read_text(errors = "replace").splitlines(); r["limit"] = {"rc": rc, "s": round(time.time() - t, 1), "rows": [json.loads(l[6:]) for l in L if l.startswith("LIMIT ")], "end": [l[:300] for l in L if not l.startswith("LIMIT ")][-6:]}
    time.sleep(5); q = subprocess.run([sys.executable, "-c", "import torch; print(int(torch.ones(1 << 20, device = 'cuda').sum()))"], capture_output = True, text = True, env = env, timeout = 300); r["limit"]["gpu_after"] = q.stdout.strip() or q.stderr[-300:]
    print("LIMIT", json.dumps({**r["limit"], "rows": r["limit"]["rows"][-5:]}), flush = True); save()


def facts():
    (tmp / "facts.py").write_text(FACTS); r["pagefile_before"] = ps("Get-CimInstance Win32_PageFileUsage | Format-List Name,AllocatedBaseSize,CurrentUsage,PeakUsage; (Get-CimInstance Win32_ComputerSystem).AutomaticManagedPagefile")
    q = subprocess.run([sys.executable, str(tmp / "facts.py"), str(H), str(tmp / "typeperf_facts.log"), str(a.fill)], capture_output = True, text = True, errors = "replace", env = env, timeout = 900); r["facts"] = [json.loads(l[5:]) for l in q.stdout.splitlines() if l.startswith("FACT ")]; r["facts_rc"] = [q.returncode, q.stderr[-500:]]
    r["adapters"] = ps(r"Get-ChildItem 'HKLM:\SOFTWARE\Microsoft\DirectX' -ErrorAction SilentlyContinue | ForEach-Object { $k = Get-ItemProperty $_.PSPath; if ($k.Description) { '' + $k.Description + ' own ' + $k.DedicatedVideoMemory + ' system ' + $k.DedicatedSystemMemory + ' shared ' + $k.SharedSystemMemory } }")
    print(json.dumps({k: r[k] for k in ("facts", "facts_rc", "adapters", "pagefile_before")}, indent = 0), flush = True); save()


def rehearse():
    """AMD CI: the kit file, unpacked, started as setup.md and run.md start it: two processes one after the other in the same folder, nothing handed over but that folder."""
    w = tmp / "laptop"; k = w / "kit"; shutil.copytree(H, k / "r23k", dirs_exist_ok = True, ignore = shutil.ignore_patterns("hubpin.py", "__pycache__")); shutil.copy(Path(__file__).resolve(), k / "r23k_probe.py"); head = Path(os.path.abspath(a.checkout)); base = Path(os.path.abspath(a.base)) if a.base else head.parent / "base"
    e = dict(E, R23K_TMP = str(w)); e.setdefault("R23K_LIMIT_MIN", "60")
    import hubpin; e["HF_ENDPOINT"] = hubpin.start()   # only here: one commit per repo, big files from the runner's mirror; it lives as long as this process
    for part, o in (("get", "out_get"), ("run", "out")):
        q = subprocess.run([sys.executable, "-u", str(k / "r23k_probe.py"), "--part", part, "--arms", a.arms, "--base", str(base), "--checkout", str(head), "--out", str(Path(o) / "obs.json")], cwd = w, env = e).returncode; d = json.loads((w / o / "obs.json").read_text(encoding = "utf-8"))
        r["runs"] += d["runs"]; r.setdefault("processes", []).append({"part": part, "pid": d.get("pid"), "rc": q, "min": d["min"], "error": d.get("error"), "check_min": d.get("check_min")}); r.update({n: d[n] for n in ("trees", "facts", "adapters", "pagefile_before", "pagefile_after") if d.get(n)})
        if d.get("error"): r["error"] = d["error"]
        for f in (w / o).glob("*.*"):
            if f.suffix in (".png", ".mp4"): shutil.copy(f, out.parent)
        save()
        if part == "get" and any(x.get("error") or any(v.get("error") for v in x["steps"].values()) for x in d["runs"]): break


r["pid"] = os.getpid()
try:
    if a.state == "head" and a.part == "get,run": rehearse()
    elif a.state == "head":
        head = Path(os.path.abspath(a.checkout)) / "studio" / "backend"; base = Path(os.path.abspath(a.base)) / "studio" / "backend" if a.base else head.parents[1].parent / "base" / "studio" / "backend"
        r["trees"] = {k: "rocm_windows_apu_own_free_bytes" in (d / "utils/hardware/hardware.py").read_text(encoding = "utf-8") for k, d in (("base", base), ("head", head))}; print("trees", r["trees"], flush = True)
        if "get" in a.part: serve("get", base, get, offline = False)
        if "run" in a.part and not any(v.get("error") for x in r["runs"] for v in x["steps"].values()) and not any(x.get("error") for x in r["runs"]):
            check({k: head if k == "P" else base for k in ("M", "P") if k in "".join(q[:1] for q in a.arms.split(","))})
            for arm in a.arms.split(","):
                if arm == "F": facts()
                elif arm == "X": limit()
                else: serve(arm, head if arm[0] == "P" else base, body)
except Exception as e: r["error"] = repr(e)[:800]
W.stop(); r["pagefile_after"] = ps("Get-CimInstance Win32_PageFileUsage | Format-List Name,AllocatedBaseSize,CurrentUsage,PeakUsage"); r["min"] = round((time.time() - T0) / 60, 1); save()
bad = [x["arm"] for x in r["runs"] if not x.get("repaired") and (x.get("error") or any(v.get("error") for n, v in x["steps"].items() if not (x["arm"] == "Mi" and n == "load")))]
print("done", r["min"], "min; steps with errors:", bad, r.get("error")); print("R23K", "END PASS" if not bad and not r.get("error") and (r["runs"] or r.get("limit")) else "END WITH ERRORS", flush = True)
