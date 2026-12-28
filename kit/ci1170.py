#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""ci1170.py WORK VK [ROCM] : unslothai/unsloth#27699. NemoChonk-Nano-95B with a picture, public packages, public model files, a Strix Halo machine with Linux or Windows. Standard library only.
Every arm is a fresh server: T0 a long text (runs over token 7,299, where text requests of the report ended), A a short question with a picture, B a long text with a picture, T1 and T2 the long text again."""
import base64, glob, json, os, re, shutil, struct, subprocess as sp, sys, time, urllib.error, urllib.request, zlib
W, VK = (os.path.abspath(x) for x in sys.argv[1:3]); ROCM = None; K = os.path.dirname(os.path.abspath(__file__)); X = ".exe" if os.name == "nt" else ""; PORT = 18447; OUT = W + "/out"; M = W + "/m"; os.makedirs(OUT, exist_ok=True); os.makedirs(M, exist_ok=True)
exe = lambda root, n: next(iter(glob.glob(root + "/**/" + n + X, recursive=True)), None); URL = "https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF/resolve/230bd63684ec5070de38c6feecec8ce2767de429/"; P = "NemoChonk-Nano-95B-A7B-Preview-"
def say(*a): print(*a, flush=True)
def get(n, size):
    p = M + "/" + n.split("/")[-1]
    for k in range(8):
        if os.path.exists(p) and os.path.getsize(p) == size: return p
        sp.run(["curl" + X, "-sSfL", "--retry", "5", "-C", "-", "-o", p, URL + n]); time.sleep(2)
    assert os.path.getsize(p) == size, "download " + n
free = shutil.disk_usage(W).free / 1e9; say("free disk %.0f GB" % free); t = time.time()
if free > 80: Q = "UD-Q4_K_XL"; MODEL = get("UD-Q4_K_XL/" + P + "UD-Q4_K_XL-00001-of-00002.gguf", 49524185280); get("UD-Q4_K_XL/" + P + "UD-Q4_K_XL-00002-of-00002.gguf", 3858659584)
elif free > 45: Q = "UD-IQ2_XXS"; MODEL = get(P + "UD-IQ2_XXS.gguf", 26760020512)
else: say("VERDICT ALL NOT RUN: disk"); sys.exit(1)
F16, BF16, MTP = get("mmproj-F16.gguf", 3339516384), get("mmproj-BF16.gguf", 3375479264), get("mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf", 3530492736); say("model", Q, "downloaded in %.0f s" % (time.time() - t))
def png(n=1288):   # a picture of the largest size that the server lets through, made here
    rows = b"".join(b"\0" + b"".join(bytes(((x * 255) // n, (y * 255) // n, 220 if (x // 92 + y // 92) % 2 else 40)) for x in range(n)) for y in range(n)); c = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d))
    return b"\x89PNG\r\n\x1a\n" + c(b"IHDR", struct.pack(">IIBBBBB", n, n, 8, 2, 0, 0, 0)) + c(b"IDAT", zlib.compress(rows, 3)) + c(b"IEND", b"")
open(W + "/big.png", "wb").write(png()); shutil.copy(K + "/test-1.jpeg", W + "/small.jpeg"); open(W + "/mid.png", "wb").write(png(756)); IMG = {n: "data:image/%s;base64,%s" % (f.split(".")[-1], base64.b64encode(open(W + "/" + f, "rb").read()).decode()) for n, f in (("small", "small.jpeg"), ("big", "big.png"), ("mid", "mid.png"))}
S = "The committee discussed water, rail and power projects in detail, and each member named one risk of project number %d. "; text = lambda n, a: "".join(S % (a + i) for i in range(n))
def post(p, b=None, t=900): return json.loads(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:%d%s" % (PORT, p), json.dumps(b).encode() if b else None, {"Content-Type": "application/json"}), timeout=t).read())
def ask(content, n, **more):
    b = {"messages": [{"role": "user", "content": content}], "max_tokens": n, "temperature": 0, "cache_prompt": False, **more}
    try: j = post("/v1/chat/completions", b)
    except urllib.error.HTTPError as e: return {"ok": False, "err": e.read().decode(errors="replace")[:230]}
    except Exception as e: return {"ok": False, "err": repr(e)[:200]}
    m = j["choices"][0]["message"]; return {"ok": True, "read": j["timings"]["prompt_n"], "wrote": j["timings"]["predicted_n"], "t/s": round(j["timings"]["predicted_per_second"], 1), "text": ((m.get("content") or "") + " | " + (m.get("reasoning_content") or ""))[:150]}
env = lambda root, more: {**{k: v for k, v in os.environ.items() if not re.search("TOKEN|SECRET|GGML_|LLAMA_", k)}, "LD_LIBRARY_PATH": os.path.dirname(exe(root, "llama-server")), **more}
SPEC = ["--model-draft", MTP, "--spec-type", "draft-mtp", "--spec-draft-n-max", "2", "--spec-draft-sampling", "probabilistic"]
OLD = os.path.abspath(sys.argv[4]) if len(sys.argv) > 4 else None; REP = ["-c", "200000", "--fit", "on", "--fit-ctx", "200000", "--fit-target", "512", "--video-fps", "1", "--video-timestamp-interval", "2000", "--metrics"]   # the launch of the report
ARMS = [("old", OLD, [*REP, *SPEC], F16, {}), ("oldbf16kv", OLD, [*REP, "--cache-type-k", "bf16", "--cache-type-v", "bf16", *SPEC, "--spec-draft-type-k", "bf16", "--spec-draft-type-v", "bf16"], F16, {}), ("new", VK, [*REP, *SPEC], F16, {}), ("old64k", OLD, ["-c", "65536", "--fit", "off", *SPEC], F16, {}), ("oldnospec", OLD, REP, F16, {})]
Z = {}
def one(arm, root, extra, proj, more):
    s = exe(root, "llama-server"); log = OUT + "/srv_%s.log" % arm; R = {}
    p = sp.Popen([s, "-m", MODEL, "--mmproj", proj, "--host", "127.0.0.1", "--port", str(PORT), "--parallel", "4", "--kv-unified", "--flash-attn", "on", "--no-context-shift", "--jinja", "--verbosity", "4", "--ctx-checkpoints", "7", "--chat-template-kwargs", '{"reasoning_effort": "high"}', *extra], stdout=open(log, "w"), stderr=sp.STDOUT, env=env(root, more), cwd=os.path.dirname(s)); t = time.time()
    try:
        while True:
            assert p.poll() is None and time.time() - t < 900, "server not ready"
            try:
                if post("/health", t=3).get("status") == "ok": break
            except Exception: time.sleep(1)
        pic = lambda q, i: [{"type": "text", "text": q}, {"type": "image_url", "image_url": {"url": IMG[i]}}]; R["load_s"] = round(time.time() - t)
        tools = [{"type": "function", "function": {"name": "tool_%d" % k, "description": "Tool number %d. " % k + text(12, 100 * k), "parameters": {"type": "object", "properties": {"path": {"type": "string", "description": "a path"}}, "required": ["path"]}}} for k in range(8)]; A = dict(tools=tools, temperature=1.0, min_p=0.01)
        R["P9K"] = ask(pic(text(118, 100) + "What is in this picture?", "big"), 48, **A); R["Txt1"] = ask(text(55, 9000) + "Write a long story about this committee.", 1500, **A); R["Pshort"] = ask(pic("What is in this picture?", "small"), 48); R["P7K"] = ask(pic(text(105, 5000) + "What is in this picture?", "mid"), 48, **A); R["P7Kb"] = ask(pic(text(106, 6000) + "What is in this picture?", "mid"), 200, **A)
        R["Txt2"] = ask(text(110, 12000) + "Write a long story about this committee.", 900, **A); R["Txt3"] = ask(text(112, 14000) + "Write a long story about this committee.", 900, **A)
    except Exception as x: R["fail"] = repr(x)[:200]; say("LOG", open(log, errors="replace").read()[-2500:])
    p.terminate()
    try: p.wait(60)
    except Exception: p.kill(); p.wait()
    time.sleep(3); L = [re.sub(r"^\S+ ", "", l.strip()) for l in open(log, errors="replace") if "non-finite" in l and "slot" in l]; Z[arm] = R; json.dump(Z, open(OUT + "/rows.json", "w"), indent=1)
    say("== %s | loaded in %s s" % (arm, R.get("load_s")))
    for k, v in R.items():
        if isinstance(v, dict): say("ROW %-9s %-8s %s" % (arm, k, "ok   %5d read %4d written %5.1f t/s  %r" % (v["read"], v["wrote"], v["t/s"], v["text"][:110]) if v["ok"] else "FAIL " + v["err"]))
    [say("    ", l[:200]) for l in L]
def nan(name, root, n, mode, proj, more):
    exe_ = W + ("/nanfind_old" if root == OLD else "/nanfind") + X
    if not os.path.exists(exe_): return
    d = os.path.dirname(exe(root, "llama-server")); shutil.copy(exe_, d + "/nanfind" + X); os.chmod(d + "/nanfind" + X, 0o755); say("== nanfind", name)
    try: r = sp.run([d + "/nanfind" + X, MODEL, proj, W + "/big.png", str(n), mode], env=env(root, more), stdout=sp.PIPE, stderr=sp.STDOUT, text=True, errors="replace", timeout=1500, cwd=d); t = r.stdout; rc = r.returncode
    except sp.TimeoutExpired as e: t = (e.stdout or b"").decode(errors="replace"); rc = "timeout"
    open(OUT + "/nan_%s.log" % name, "w").write(t); L = [l for l in t.splitlines() if re.match(r"HIT|    src|EMBD|LARGEST|CHUNK|LOGITS|VERDICT", l)]; say("\n".join(l[:420] for l in L[:120]) or t[-1500:]); say("nanfind", name, "rc", rc)
for a in ARMS: one(*a)
FAILED = [a for a, R in Z.items() if any(isinstance(v, dict) and not v["ok"] for v in R.values())]; say("failed arms", FAILED); root = OLD if any(a.startswith("old") for a in FAILED) else VK
nan("none", root, 0, "none", F16, {}); nan("long_none", root, 6500, "none", F16, {}); nan("all", root, 0, "all", F16, {})
if FAILED: nan("long_all", root, 6500, "all", F16, {}); nan("all_vitcpu", root, 0, "all", F16, {"VIT_CPU": "1"}); nan("nof16", root, 0, "none", F16, {"GGML_VK_DISABLE_F16": "1"}); nan("nocoop", root, 0, "none", F16, {"GGML_VK_DISABLE_COOPMAT": "1", "GGML_VK_DISABLE_COOPMAT2": "1"}); nan("projbf16", root, 0, "none", BF16, {})
say("VERDICT", json.dumps({a: "".join("." if isinstance(v, dict) and v["ok"] else "X" for k, v in R.items() if isinstance(v, dict)) or "not started" for a, R in Z.items()}), "| order: 9K with big picture, text, short with picture, 7K with picture twice, text, text"); say("=== DONE"); sys.exit(0 if Z.get("old", {}).get("P9K") else 1)
