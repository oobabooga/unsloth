#!/usr/bin/env python3
"""preempt_win.py --work W [--n-prompt 4000] [--n-predict 128] [--ctx 6144] [--preempt-mib 4096] [--budget-min 80]
#735 / #736 DSV4 KV preemption 2-client arm on Windows gfx1151 Vulkan (port of temp/dsv4pre/gpu_kit/run_kit.sh, scaled to this host):
llama-server straight from W/bins/<cand|base> on the DeepSeek-V4.1-Flash-1214 UD-IQ1_S GGUF drv.py downloaded (W/out/models_root.txt),
Studio's Vulkan argv shape (-np 2 --kv-unified --fit on -fa on --no-context-shift) with -c sized so two prompts contend:
  on  : cand + --preempt-ram: Studio warm-up, prompts (exact N tokens via /tokenize), solo A, solo B, pair, decode
  off : cand + --preempt-ram + LLAMA_DSV4_PREEMPT_POOL=0: pair (expect one HTTP 500 "Context size has been exceeded")
  rel : release, no --preempt-ram (markerless): decode, solo A, solo B, pair (reported, not gated)
then verdict.py OUT N_PREDICT (decode A/A reps reduced to 1 each: the decode gate there is advisory here). Writes W/out/preempt/."""
import argparse, glob, json, os, socket, subprocess, sys, time, urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "GH_TOKEN", "GITHUB_TOKEN"):
    os.environ.pop(k, None)
ap = argparse.ArgumentParser()
ap.add_argument("--work", required=True); ap.add_argument("--n-prompt", type=int, default=4000); ap.add_argument("--n-predict", type=int, default=128)
ap.add_argument("--ctx", type=int, default=6144); ap.add_argument("--preempt-mib", type=int, default=4096); ap.add_argument("--budget-min", type=float, default=80); ap.add_argument("--dec-rounds", type=int, default=3); ap.add_argument("--decode-only", action="store_true"); ap.add_argument("--dec-arms", default="base:base:,cand:cand:,base_aa:base:,cand_aa:cand:")
A = ap.parse_args()
T0 = time.time()
W = Path(A.work); O = W / "out" / "preempt"; O.mkdir(parents=True, exist_ok=True)
LOG = open(O / "kit.log", "a", encoding="utf-8")


def log(*a):
    s = "[%s +%ds] %s" % (time.strftime("%H:%M:%S"), int(time.time() - T0), " ".join(str(x) for x in a))
    print(s, flush=True); LOG.write(s + "\n"); LOG.flush()


assert 2 * (A.n_prompt + A.n_predict) > A.ctx >= A.n_prompt + A.n_predict, "ctx does not make the pair contend"
mr = (W / "out" / "models_root.txt").read_text(encoding="utf-8").strip()
M = sorted(glob.glob(os.path.join(mr, "**", "DeepSeek-V4.1-Flash-1214-UD-IQ1_S-00001-of-00005.gguf"), recursive=True))
if not M:
    log("FATAL no model under", mr); sys.exit(2)
M = M[0]
DR = sorted(glob.glob(os.path.join(mr, "**", "dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf"), recursive=True))
DRAFT = DR[0] if DR else None
s_ = socket.socket(); s_.bind(("127.0.0.1", 0)); PORT = s_.getsockname()[1]; s_.close()
URL = "http://127.0.0.1:%d" % PORT


def argv(binname, preempt, ctx, np_=2):
    exe = str(W / "bins" / binname / "llama-server.exe")
    # Studio's own Windows gfx1151 Vulkan argv for this model (run 50250007194 cand_32k spawn), with -np 2 / -c ctx / our port
    a = [exe, "-m", M, "--port", str(PORT), "--parallel", str(np_), "--flash-attn", "on", "--no-context-shift", "-c", str(ctx), "--alias", "test",
         "--fit", "on", "--metrics", "--kv-unified", "--fit-ctx", str(ctx), "--jinja"]
    if DRAFT:
        a += ["--model-draft", DRAFT, "--spec-type", "draft-dspark", "--spec-draft-n-max", "3", "--spec-draft-n-ubatch", "64"]
    a += ["--device", "Vulkan0", "--load-mode", "mmap", "--lazy-mode", "on", "--fit-target", "17408"]
    return a + (["--preempt-ram", str(A.preempt_mib)] if preempt else [])


SRV = None


def start(name, binname, preempt, env=None, ctx=None, np_=2):
    global SRV
    a = argv(binname, preempt, ctx or A.ctx, np_)
    log("--- start", name, " ".join(a), "env", env or {})
    lf = open(O / ("srv_%s.log" % name), "w", encoding="utf-8", errors="replace")
    SRV = subprocess.Popen(a, stdout=lf, stderr=subprocess.STDOUT, env=dict(os.environ, **(env or {})), cwd=str(W / "bins" / binname),
                           creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0)
    t0 = time.time()
    while time.time() - t0 < 1800:
        if SRV.poll() is not None:
            log("server", name, "died rc", SRV.returncode); return False
        try:
            with urllib.request.urlopen(URL + "/health", timeout=5) as r:
                if r.status == 200:
                    break
        except Exception:
            pass
        time.sleep(3)
    else:
        log("server", name, "not ready in 30 min"); return False
    try:
        with urllib.request.urlopen(URL + "/props", timeout=30) as r:
            (O / ("props_%s.json" % name)).write_bytes(r.read())
    except Exception as e:
        log("props failed", e)
    log("loaded", name, "in", round(time.time() - t0), "s")
    r = subprocess.run([sys.executable, str(HERE / "studio_warmup.py"), URL, "--timeout", "600", "--log", str(O / ("warmup_%s.log" % name))],
                       capture_output=True, text=True, encoding="utf-8")
    log(name, (r.stdout or r.stderr).strip()[-300:])
    return True


def stop():
    global SRV
    if SRV and SRV.poll() is None:
        if os.name == "nt":
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(SRV.pid)], capture_output=True)
        else:
            SRV.kill()
        SRV.wait(60)
    time.sleep(5)


def ensure_prompts():
    if not (O / "prompts.json").exists():
        C("prompts", "--out", "prompts.json", "--n", str(A.n_prompt))


def C(*a):
    r = subprocess.run([sys.executable, str(HERE / "clients.py"), "--url", URL] + list(a), capture_output=True, text=True, encoding="utf-8", cwd=str(O))
    log("clients", " ".join(a), "rc", r.returncode, (r.stdout + r.stderr).strip()[-600:])


def left():
    return A.budget_min * 60 - (time.time() - T0)


def grep(name, pats):
    t = (O / ("srv_%s.log" % name)).read_text(encoding="utf-8", errors="replace").splitlines()
    return [l[-300:] for l in t if any(p in l for p in pats)]


for b in ("cand", "base"):
    r = subprocess.run([str(W / "bins" / b / "llama-server.exe"), "--version"], capture_output=True, text=True)
    log(b, "version", (r.stdout + r.stderr).strip()[-200:])
    hits = set()
    for f in glob.glob(str(W / "bins" / b / "*.dll")) + [str(W / "bins" / b / "llama-server.exe")]:
        d = open(f, "rb").read()
        for m in (b"LLAMA_ARG_PREEMPT_RAM", b"LLAMA_DSV4_PREEMPT_POOL"):
            if m in d:
                hits.add(m.decode())
    log(b, "markers", sorted(hits))
N = str(A.n_predict)
if not A.decode_only and start("on", "cand", True):
    for l in grep("on", ["preemption:", "shared by all sequences", "Vulkan0", "model buffer size"])[:12]:
        log("  on:", l)
    ensure_prompts()
    C("solo", "--prompts", "prompts.json", "--which", "A", "--out", "on_solo_A.json", "--n-predict", N)
    C("solo", "--prompts", "prompts.json", "--which", "B", "--out", "on_solo_B.json", "--n-predict", N)
    C("pair", "--prompts", "prompts.json", "--out", "on_pair.json", "--n-predict", N)
    log("park log lines:", len(grep("on", ["preempted:"])), grep("on", ["park", "resume", "restore"])[-8:])
    C("decode", "--out", "dec_cand_1.json")
stop()
if not A.decode_only and left() > 15 * 60 and start("off", "cand", True, {"LLAMA_DSV4_PREEMPT_POOL": "0"}):
    ensure_prompts()
    C("pair", "--prompts", "prompts.json", "--out", "off_pair.json", "--n-predict", N)
stop()
if not A.decode_only and left() > 15 * 60 and start("rel", "base", False):
    ensure_prompts()
    C("decode", "--out", "dec_rel_1.json")
    C("solo", "--prompts", "prompts.json", "--which", "A", "--out", "rel_solo_A.json", "--n-predict", N)
    C("solo", "--prompts", "prompts.json", "--which", "B", "--out", "rel_solo_B.json", "--n-predict", N)
    C("pair", "--prompts", "prompts.json", "--out", "rel_pair.json", "--n-predict", N)
stop()
# decode A/A (coordinator 12-18): Studio's 32K Vulkan argv (-np 4 -c 32768, dspark draft), fresh server per launch, Studio warm-up,
# interleaved base / cand / base_aa / cand_aa x dec_rounds; single-user 512-token greedy decode (clients.py decode)
DEC = {}
for rnd in range(1, A.dec_rounds + 1):
    for spec in A.dec_arms.split(","):
        nm, b, ev = spec.split(":", 2)
        env = dict(kv.split("=", 1) for kv in ev.split(";") if kv)
        if left() < 8 * 60:
            log("decode A/A: budget out at", nm, rnd); break
        tag = "dec_%s_r%d" % (nm, rnd)
        if start(tag, b, False, env=env, ctx=32768, np_=4):
            C("decode", "--out", tag + ".json")
            try:
                d = json.load(open(O / (tag + ".json"), encoding="utf-8"))
                v = d[0].get("tps") if d and d[0].get("status") == 200 else None
            except Exception as e:
                v = None; log("decode parse", tag, e)
            DEC.setdefault(nm, []).append(v); log("decode", tag, v)
        stop()
json.dump(DEC, open(O / "decode_aa.json", "w", encoding="utf-8"), indent=1)
log("DECODE A/A", json.dumps(DEC))
r = subprocess.run([sys.executable, str(HERE / "verdict.py"), str(O), N], capture_output=True, text=True, encoding="utf-8")
(O / "verdict.txt").write_text(r.stdout + r.stderr, encoding="utf-8")
log("verdict rc", r.returncode, (r.stdout + r.stderr)[-1500:])
log("PREEMPT DONE")
