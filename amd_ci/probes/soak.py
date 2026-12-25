"""Drive one Studio arm: chats, many GGUF loads, many in-process image loads. Reads GC pauses and memory from srv.py."""
import argparse, json, os, shutil, signal, statistics, subprocess, sys, time, urllib.error, urllib.request

p = argparse.ArgumentParser()
for f in ("name", "repo", "python", "home", "sdxl", "out", "llama", "fakehome", "hf_home"):
    p.add_argument("--" + f, required=f not in ("llama",), default="")
p.add_argument("--port", type=int, required=True)
p.add_argument("--chats", type=int, default=400)
p.add_argument("--gguf_cycles", type=int, default=20)
p.add_argument("--image_cycles", type=int, default=40)
p.add_argument("--census", default="")
p.add_argument("--gguf", default="unsloth/gemma-3-270m-it-GGUF")
p.add_argument("--variant", default="UD-Q4_K_XL")
a = p.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__))
BASE, STATS = f"http://127.0.0.1:{a.port}", f"http://127.0.0.1:{a.port + 500}"
tok = {}


def req(method, path, body=None, base=BASE, timeout=600, raise_=True):
    r = urllib.request.Request(base + path, method=method, data=None if body is None else json.dumps(body).encode(),
                               headers={"Content-Type": "application/json", **({"Authorization": "Bearer " + tok["t"]} if tok and base == BASE else {})})
    try:
        with urllib.request.urlopen(r, timeout=timeout) as h:
            d = h.read()
            return json.loads(d) if d else None
    except urllib.error.HTTPError as e:
        msg = e.read().decode(errors="replace")[:600]
        if e.code == 401 and path != "/api/auth/login":
            login(); return req(method, path, body, base, timeout, raise_)
        if raise_:
            raise RuntimeError(f"{method} {path} {e.code}: {msg}") from None
        return {"error": e.code, "msg": msg}


def login():
    tok.clear()
    tok["t"] = req("POST", "/api/auth/login", {"username": "unsloth", "password": PW})["access_token"]


shutil.rmtree(a.home, ignore_errors=True)
os.makedirs(a.home)
env = {**os.environ, "HOME": a.fakehome, "HF_HOME": a.hf_home, "UNSLOTH_STUDIO_HOME": a.home, "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4"}
if a.llama:
    env["UNSLOTH_LLAMA_CPP_PATH"] = a.llama
log = open(a.out + ".server.log", "w", encoding="utf-8")
srv = subprocess.Popen([a.python, "-u", os.path.join(HERE, "srv.py"), a.repo, str(a.port), str(a.port + 500)] + ([a.census] if a.census else []),
                       stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env, start_new_session=os.name != "nt")
res = {"arm": a.name, "repo": a.repo, "head": subprocess.run(["git", "-C", a.repo, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(), "phases": {}}


def snap(name, live=True):
    s = req("GET", "/stats" + ("?live" if live else ""), base=STATS)
    s.pop("gc", None) if name != "end" else None
    res["phases"][name] = s
    print(a.name, name, {k: v for k, v in s.items() if k not in ("gc", "freeze_info")}, flush=True)
    return s


def pauses(since):
    ps = req("GET", f"/pauses?{since}", base=STATS)
    full = [x[2] for x in ps if x[1] == 2]
    return since + len(ps), {"full": len(full), "full_max_ms": round(max(full, default=0), 1), "full_total_ms": round(sum(full), 1),
                             "any_max_ms": round(max((x[2] for x in ps), default=0), 1), "over_100ms": sum(x[2] > 100 for x in ps)}


def chats(n, tag):
    n0, _ = pauses(0)
    text = "The quick brown fox jumps over the lazy dog near the river bank while seven wizards brew coffee. " * 2
    hist = []
    for i in range(80):
        hist += [{"role": "user", "content": f"{i}: {text}"}, {"role": "assistant", "content": f"ok {i}. {text}"}]
    lat, big = [], []
    for i in range(n):
        t = time.perf_counter()
        req("POST", "/api/inference/chat/completions", {"model": "default", "messages": hist + [{"role": "user", "content": f"say {i % 7}"}], "stream": False, "max_tokens": 4, "temperature": 0.0})
        lat.append((time.perf_counter() - t) * 1000)
    _, ps = pauses(n0)
    tail = sorted(lat[1:])
    res["phases"][tag] = {"n": n, "median_ms": round(statistics.median(tail), 1), "p99_ms": round(tail[int(len(tail) * .99)], 1), "max_ms": round(tail[-1], 1), **ps}
    print(a.name, tag, res["phases"][tag], flush=True)


def load_gguf(ctx=16384):
    req("POST", "/api/inference/load", {"model_path": a.gguf, "gguf_variant": a.variant, "max_seq_length": ctx})
    for _ in range(600):
        st = req("GET", "/api/inference/status")
        if st.get("loaded") and not st.get("loading"):
            return st
        time.sleep(.3)
    raise RuntimeError("gguf never loaded")


def unload_gguf():
    for m in req("GET", "/api/inference/status").get("loaded") or []:
        req("POST", "/api/inference/unload", {"model_path": m}, raise_=False)


try:
    for _ in range(600):
        try:
            urllib.request.urlopen(BASE + "/api/health", timeout=2).read(); break
        except Exception:
            if srv.poll() is not None:
                raise SystemExit("server died: " + open(a.out + ".server.log", encoding="utf-8", errors="replace").read()[-3000:])
            time.sleep(.5)
    boot = os.path.join(a.home, "auth", ".bootstrap_password")
    for _ in range(60):
        if os.path.exists(boot):
            break
        time.sleep(.5)
    PW = open(boot).read().strip()
    login()
    new = "Soak-pass-26438!"
    req("POST", "/api/auth/change-password", {"current_password": PW, "new_password": new}); PW = new; login()
    snap("boot")
    if a.chats:
        load_gguf(); chats(a.chats, "chat_before"); snap("after_chat"); unload_gguf()
    if a.gguf_cycles:
        rows = []
        n0, _ = pauses(0)
        for i in range(a.gguf_cycles):
            load_gguf(4096); req("POST", "/api/inference/chat/completions", {"model": "default", "messages": [{"role": "user", "content": "hi"}], "stream": False, "max_tokens": 4}); unload_gguf()
            if i in (0, 1, 2, 4, 9) or i == a.gguf_cycles - 1 or i % 10 == 9:
                rows.append((i + 1, req("GET", "/stats", base=STATS)["rss_mb"]))
        res["phases"]["gguf_cycles"] = {"rss_by_cycle": rows, **pauses(n0)[1]}
        print(a.name, "gguf_cycles", res["phases"]["gguf_cycles"], flush=True); snap("after_gguf")
    if a.image_cycles:
        rows = []; n0, _ = pauses(0)
        for i in range(a.image_cycles):
            t = time.perf_counter()
            req("POST", "/api/inference/images/load", {"model_path": a.sdxl, "model_kind": "pipeline", "speed_mode": "off", "memory_mode": "fast"})
            for _ in range(1200):
                st = req("GET", "/api/inference/images/status")
                pr = req("GET", "/api/inference/images/load-progress")
                if pr.get("phase") == "error":
                    raise RuntimeError(str(pr)[:600])
                if st.get("loaded") and not st.get("loading"):
                    break
                time.sleep(.1)
            load_s = time.perf_counter() - t; t = time.perf_counter()
            g = req("POST", "/api/inference/images/generate", {"prompt": "a red cube", "width": 256, "height": 256, "steps": 2, "seed": 0})
            assert g.get("images"), str(g)[:300]
            gen_s = time.perf_counter() - t
            loaded = req("GET", "/stats?live", base=STATS) if i in (0, a.image_cycles - 1) else {}
            req("POST", "/api/inference/images/unload", {})
            s = req("GET", "/stats?live", base=STATS)
            rows.append({"cycle": i + 1, "load_s": round(load_s, 2), "gen_s": round(gen_s, 2), "loaded_weights_mb": loaded.get("live_weights_mb"), **{k: s.get(k) for k in ("rss_mb", "freeze", "live_modules", "live_weights_mb", "cuda_alloc_mb", "unfrozen_objects", "collect_ms")}})
            if i < 3 or i % 5 == 4:
                print(a.name, rows[-1], flush=True)
        res["phases"]["image_cycles"] = {"rows": rows, **pauses(n0)[1]}
        snap("after_images")
    if a.chats:
        load_gguf(); chats(a.chats, "chat_after"); unload_gguf()
    snap("end")
    res["ok"] = True
finally:
    json.dump(res, open(a.out, "w"), indent=1)
    if os.name == "nt":
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(srv.pid)], capture_output=True)
    else:
        try:
            os.killpg(srv.pid, signal.SIGTERM); srv.wait(30)
        except Exception:
            try:
                os.killpg(srv.pid, signal.SIGKILL)
            except Exception:
                pass
