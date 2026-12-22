"""Real Studio launch of Muse Glimmer with a picture, with the change on and off, then encoder timing on the same card.
Runs after cloud_pool --studio (STUDIO_PYTHON, STUDIO_BACKEND, UNSLOTH_STUDIO_HOME are set)."""
import base64, difflib, glob, json, os, re, secrets, signal, socket, subprocess, sys, time, urllib.request
H = os.path.dirname(os.path.abspath(__file__)); T0 = time.time(); R = {}
def log(*a): print(f"[{time.time() - T0:7.1f}]", *a, flush=True)
f = lambda n: os.path.abspath(next(iter(glob.glob(H + "/**/" + n, recursive=True) + glob.glob("./**/" + n, recursive=True))))
def save(): json.dump(R, open("studio_px.json", "w"), indent=1, default=str)
def js(url, body=None, tok=None, to=60):
    h = {"Content-Type": "application/json", **({"Authorization": "Bearer " + tok} if tok else {})}
    return json.load(urllib.request.urlopen(urllib.request.Request(url, json.dumps(body).encode() if body is not None else None, h), timeout=to))
def smi():
    d = glob.glob("/sys/class/drm/card*/device/mem_info_vram_used")
    if d: return [f"{int(open(x).read()) >> 20}+{int(open(x.replace('vram_used', 'gtt_used')).read()) >> 20} of {int(open(x.replace('vram_used', 'vram_total')).read()) >> 20} MiB" for x in d]
    return subprocess.getoutput("nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader")
def server():
    for d in glob.glob("/proc/[0-9]*"):
        try: c = [x.decode() for x in open(d + "/cmdline", "rb").read().split(b"\0") if x]
        except OSError: continue
        if c and os.path.basename(c[0]) == "llama-server": return int(d[6:]), c
    return None, []
HOME = os.environ["UNSLOTH_STUDIO_HOME"]; PY = os.environ["STUDIO_PYTHON"]; BE = os.environ["STUDIO_BACKEND"]; REPO = "unsloth/Muse-Glimmer-1.5-30B-GGUF"; VAR = os.environ.get("PX_VARIANT", "UD-Q4_K_XL"); log(smi(), PY, BE)
subprocess.check_call([sys.executable, f("gen.py"), "pics"]); QA = [q for q in json.load(open("pics/qa.json")) if "2560x1920" in q["img"] and (not os.environ.get("PX_KINDS") or q["kind"] in os.environ["PX_KINDS"].split(","))]; log(len(QA), "questions on the largest pages")
norm = lambda s: re.sub(r"\s+", " ", s.strip().strip("*`\"'").rstrip(".").replace("$", "").strip("*`\"' ")).lower(); PW = None
def round_(name, env):
    global PW
    s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close(); B = f"http://127.0.0.1:{port}"; lf = f"studio_{name}.log"
    p = subprocess.Popen([PY, "run.py", "--host", "127.0.0.1", "--port", str(port)], cwd=BE, env={**os.environ, **env}, stdout=open(lf, "w"), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True); r = R[name] = dict(env=env)
    try:
        for _ in range(400):
            try: js(B + "/api/health", to=3); break
            except Exception:
                if p.poll() is not None: raise RuntimeError("studio exited: " + open(lf).read()[-1500:])
                time.sleep(2)
        if PW is None:
            bp = open(HOME + "/auth/.bootstrap_password").read().strip(); t = js(B + "/api/auth/login", dict(username="unsloth", password=bp)); PW = secrets.token_urlsafe(16)
            t = js(B + "/api/auth/change-password", dict(current_password=bp, new_password=PW), t["access_token"])
        else: t = js(B + "/api/auth/login", dict(username="unsloth", password=PW))
        tok = t["access_token"]; log(name, "studio up"); t1 = time.time()
        try: js(B + "/api/inference/load", dict(model_path=REPO, gguf_variant=VAR), tok, 3000)
        except urllib.error.HTTPError as e: raise RuntimeError(f"load HTTP {e.code} {e.read()[:800]}")
        st = js(B + "/api/inference/status", tok=tok); r["load_s"] = round(time.time() - t1, 1); r["status"] = {k: st.get(k) for k in ("loaded", "gguf_variant", "context_length", "is_vision", "llama_cpp_installed_tag", "speculative_type", "memory_warning")}
        pid, c = server(); c = [("KEY" if i and "api-key" in c[i - 1] else x) for i, x in enumerate(c)]; r["argv"] = c; r["smi"] = smi(); log(name, "argv", " ".join(c)); log(name, r["status"], r["smi"]); save()
        m = st["loaded"][0] if isinstance(st.get("loaded"), list) and st["loaded"] else REPO; r["rows"] = []
        for q in QA:
            u = "data:image/png;base64," + base64.b64encode(open("pics/" + q["img"], "rb").read()).decode(); t2 = time.time()
            j = js(B + "/v1/chat/completions", dict(model=m, temperature=0, max_tokens=int(os.environ.get("PX_MAX", "4096")), stream=False, messages=[dict(role="user", content=[dict(type="image_url", image_url=dict(url=u)), dict(type="text", text=q["q"])])]), tok, 900)
            m0 = j["choices"][0]["message"]; g = m0.get("content") or ""; g2 = re.sub(r"<think>.*?</think>", "", g, flags=re.S); r["rows"].append(dict(q, got=g2[:80], ok=norm(g2) == norm(q["a"]), raw=g[-200:], rlen=len(m0.get("reasoning_content") or ""), rtail=(m0.get("reasoning_content") or "")[-200:], fin=j["choices"][0].get("finish_reason"), n_out=(j.get("usage") or {}).get("completion_tokens"), n_prompt=(j.get("usage") or {}).get("prompt_tokens"), s=round(time.time() - t2, 1))); save()
        log(name, [(x["px"], x["ok"], x["fin"], x["n_out"], x["got"][:20]) for x in r["rows"]]); r["score"] = f"{sum(x['ok'] for x in r['rows'])}/{len(r['rows'])}"; r["smi_after"] = smi(); log("SCORE", name, r["score"], "prompt tokens", sorted({x["n_prompt"] for x in r["rows"]}), r["smi_after"])
        r["studio_line"] = [l.strip()[-260:] for l in open(lf, errors="replace") if "Pictures may take" in l]; log(name, "log line", r["studio_line"])
        L = sorted(glob.glob(HOME + "/**/llama-server/llama-*.log", recursive=True), key=os.path.getmtime)
        if L: r["llama"] = [l.strip()[-220:] for l in open(L[-1], errors="replace") if re.search(r"image_max|worst-case memory|encoded in|encoding done|prompt eval time|error|warn", l)][:80]
    except Exception as e: r["err"] = repr(e)[:2000]; log("ERR", name, r["err"])
    finally:
        os.killpg(p.pid, signal.SIGTERM); time.sleep(8)
        try: os.killpg(p.pid, signal.SIGKILL)
        except OSError: pass
        q, _ = server()
        if q: os.kill(q, signal.SIGKILL)
        time.sleep(5); save()
round_("new", {}); round_("off", {"UNSLOTH_IMAGE_DETAIL": "0"})
a, b = R["off"].get("argv", []), R["new"].get("argv", []); ig = lambda c: [x for i, x in enumerate(c) if not (i and c[i - 1] == "--port") and x != "--port"]
R["argv_diff"] = [d for d in difflib.ndiff(ig(a), ig(b)) if d[0] in "+-"]; log("ARGV_DIFF", R["argv_diff"]); save()
if b and os.environ.get("PX_COST", "1") != "0":  # encoder and prompt time on this card with the projector file Studio picked
    v = lambda n: b[b.index(n) + 1]; cfg = dict(paths=[v("-m") if "-m" in b else v("--model"), v("--mmproj")], repo=REPO, gguf="", mmproj="", kw={"reasoning_effort": "low"}, sq=1, flavor=os.environ.get("PX_FLAVOR", "cuda13-older"),
        ts=os.environ.get("PX_TS", "4,11"), arms=[dict(name=n, lim=l, quality=False) for n, l in (("d0", 0), ("l2048", 2048), ("d0b", 0), ("l2048b", 2048))]); log(cfg["paths"])
    subprocess.call([sys.executable, "-u", f("job.py"), json.dumps(cfg)])
print("STUDIO_PX_DONE", flush=True); sys.exit(0 if all("score" in R[k] for k in ("new", "off")) else 1)
