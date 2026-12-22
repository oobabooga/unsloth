#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""hsq.py --work W --ctl auto|systemd|docker|emu --gfx gfx1151|gfx120X --arms A,B,.. [--models q59,g26] [--rounds 3] [--emu-check]
CPU-quota sweep for blocking HIP host waits. One fresh llama-server per (model, round, arm); inside it the quota is changed between
requests (the scheduler applies it at once), the prompts always come in the same order, the quota order rotates per round.
Real quota = a cgroup v2 cpu.max (rootless systemd user scope, else an unprivileged docker container); emu = cpucap (user space, 100 ms
periods) for hosts with a read-only cgroup. Arms: OFF / OFF_aa / BLOCK = published bundle (BLOCK: hipshim.so calls
hipSetDeviceFlags(hipDeviceScheduleBlockingSync) before the first stream); P_OFF / P_OFF_aa / P_BLOCK = patched build, BASE = its base."""
import argparse, glob, hashlib, json, os, shutil, signal, subprocess, sys, tarfile, time, urllib.request
HERE = os.path.dirname(os.path.abspath(__file__))
for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "GH_TOKEN", "GITHUB_TOKEN"):
    os.environ.pop(k, None)
REL = "https://github.com/unslothai/llama.cpp/releases/download/b13171-mix-036ab38/app-b13171-mix-036ab38-linux-x64-rocm-%s.tar.gz"
SHA = {"gfx1151": "b65c9a99c0a77f83ad789ae38098bce6f7d6ac43f029234974482fe2fd7ceb4b", "gfx120X": "a8229513ae50b2ed8fd62f26c364d1b5104fe9d1ac5d9509e440605364105ac5"}
G, Q = "https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF/resolve/c099eb48e663fd284577b04978a94ffccb261841/", "https://huggingface.co/unsloth/Qwen3.5-9B-GGUF/resolve/3885219b6810b007914f3a7950a8d1b469d598a5/"
FILES = {"q59": [(Q, "Qwen3.5-9B-UD-Q4_K_XL.gguf", 5966095584, "6f5d30666c2d8ae16a306e616d95341dcf3cc46810df84d7e6f5a7d1e4c1b293")],
         "g26": [(G, "gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf", 17010980576, "ef728c8e0c337fd1067b947af006e38a9ef2419e56feced4fd29b4bf0636e30c"),
                 (G, "mtp-gemma-4-26B-A4B-it.gguf", 461766816, "6326fb9f5e487aa8dcdd313a091e3c67724cb2a666ec3b7d2895b5b26d93ed1b")]}
COMMON = "--host 127.0.0.1 --port 18431 --parallel 4 --flash-attn on --no-context-shift -c 32768 --cache-ram 0 -ngl -1 --fit off --metrics --kv-unified --threads 1 --jinja --verbosity 4".split()
EXTRA = {"q59": "--spec-default --reasoning off --ctx-checkpoints 5".split(),
         "g26": ["--spec-type", "draft-mtp", "--spec-draft-n-max", "2", "--spec-draft-n-ubatch", "4", "--reasoning", "on", "--chat-template-kwargs", '{"preserve_thinking": false}', "--ctx-checkpoints", "2"]}
QUOTAS = ["0.5", "0.7", "0.85", "1", "1.2", "1.5", "max"]
PROMPTS = ["Explain how a suspension bridge carries load, step by step.", "Write a short story about a lighthouse keeper who finds a map.",
           "Compare quicksort and mergesort: complexity, memory use and stability.", "Describe the water cycle for a ten year old.",
           "What caused the fall of the Western Roman Empire? Give several factors.", "Write a Python class for an LRU cache with tests.",
           "Give a detailed recipe for vegetable lasagne.", "Explain the difference between TCP and UDP with examples."]
WARM = "Name three uses of copper."
URL = "http://127.0.0.1:18431"


def log(*a):
    print(time.strftime("[%H:%M:%S]", time.gmtime()), *a, flush=True)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(16 << 20), b""):
            h.update(b)
    return h.hexdigest()


def fetch(url, dst, want, size=None):
    if not (os.path.exists(dst) and (size is None or os.path.getsize(dst) == size)):
        subprocess.run(["curl", "-sSfL", "--retry", "5", "-C", "-", "-o", dst + ".part", url], check=True); os.rename(dst + ".part", dst)
    got = sha(dst)
    if not got.startswith(want):
        os.remove(dst); sys.exit("SHA_BAD %s %s" % (dst, got))
    log("sha ok", os.path.basename(dst), got[:12])


def cpu_ns(pid):
    return time.clock_gettime(((~pid) << 3) | 2)


def sh(*a, **k):
    return subprocess.run(a, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, **k)


class Ctl:
    """start(cmd, env, log) -> pid of llama-server; set(q); stop()"""
    def __init__(s, kind, W):
        s.kind, s.W, s.n = kind, W, 0

    def start(s, cmd, env, lp):
        s.n += 1; s.name = "hsq%d-%d" % (os.getpid(), s.n); s.cap = None; s.f = open(lp, "w")
        if s.kind == "systemd":
            s.p = subprocess.Popen(["systemd-run", "--user", "--scope", "--quiet", "--unit", s.name, "-p", "CPUAccounting=yes"] + cmd, env={**os.environ, **env}, stdout=s.f, stderr=s.f)
            pid = s.p.pid
        elif s.kind == "docker":
            g = sorted({str(os.stat(d).st_gid) for d in ["/dev/kfd"] + glob.glob("/dev/dri/renderD*")})
            a = ["docker", "run", "--rm", "--name", s.name, "--network", "host", "--cpu-period", "100000", "--cpu-quota", "-1", "--user", "%d:%d" % (os.getuid(), os.getgid()), "--device", "/dev/kfd", "--device", "/dev/dri", "-v", "%s:%s" % (s.W, s.W)]
            for x in g: a += ["--group-add", x]
            for k, v in env.items(): a += ["-e", "%s=%s" % (k, v)]
            s.p = subprocess.Popen(a + ["hsq-img"] + cmd, stdout=s.f, stderr=s.f); pid = None
            for _ in range(100):
                time.sleep(0.3); r = sh("docker", "inspect", "-f", "{{.State.Pid}}", s.name).stdout.strip()
                if r.isdigit() and int(r) > 0: pid = int(r); break
        else:
            s.p = subprocess.Popen(cmd, env={**os.environ, **env}, stdout=s.f, stderr=s.f); pid = s.p.pid
        s.pid = pid
        return pid

    def ready(s):
        if s.kind == "emu":
            s.qf = os.path.join(s.W, "quota.txt"); open(s.qf, "w").write("max\n")
            s.cap = subprocess.Popen([os.path.join(HERE, "cpucap"), str(s.pid), s.qf, os.path.join(s.W, "cap.txt")])

    def set(s, q):
        if s.kind == "systemd":
            r = sh("systemctl", "--user", "set-property", "--runtime", s.name + ".scope", "CPUQuota=" + ("" if q == "max" else "%g%%" % (float(q) * 100)))
        elif s.kind == "docker":
            r = sh("docker", "update", "--cpu-quota", "-1" if q == "max" else str(round(float(q) * 100000)), s.name)
        else:
            open(s.qf + ".n", "w").write(q + "\n"); os.replace(s.qf + ".n", s.qf); time.sleep(0.25); return "emu " + q
        if r.returncode: raise RuntimeError("quota set failed: " + r.stdout)
        time.sleep(0.25)
        return s.cg("cpu.max")

    def cg(s, f):
        try:
            for ln in open("/proc/%d/cgroup" % s.pid):
                if ln.startswith("0::"): return open("/sys/fs/cgroup" + ln.strip()[3:] + "/" + f).read().strip()
        except Exception as e:
            return "?%s" % type(e).__name__

    def thr(s):
        """throttled seconds so far"""
        if s.kind == "emu":
            try: return int(open(os.path.join(s.W, "cap.txt")).read().split()[2]) / 1e9
            except Exception: return 0.0
        for ln in (s.cg("cpu.stat") or "").splitlines():
            if ln.startswith("throttled_usec"): return int(ln.split()[1]) / 1e6
        return 0.0

    def stop(s):
        if s.cap: s.cap.send_signal(signal.SIGTERM); s.cap.wait(); s.cap = None
        if s.kind == "docker": sh("docker", "rm", "-f", s.name)
        else:
            s.p.terminate()
            try: s.p.wait(30)
            except Exception: s.p.kill()
        try: s.p.wait(30)
        except Exception: pass
        s.f.close(); time.sleep(2)


def chat(prompt, n):
    b = json.dumps({"messages": [{"role": "user", "content": prompt}], "max_tokens": n, "temperature": 0, "stream": False, "cache_prompt": False}).encode()
    t = time.time(); r = json.loads(urllib.request.urlopen(urllib.request.Request(URL + "/v1/chat/completions", b, {"Content-Type": "application/json"}), timeout=600).read())
    m = r["choices"][0]["message"]; txt = (m.get("reasoning_content") or "") + "\x00" + (m.get("content") or "")
    return r["timings"], hashlib.sha256(txt.encode()).hexdigest()[:16], time.time() - t


def healthy(c, lp, limit=900):
    t = time.time()
    while time.time() - t < limit:
        if c.p.poll() is not None: return False
        try:
            if urllib.request.urlopen(URL + "/health", timeout=3).status == 200: return True
        except Exception: pass
        time.sleep(0.5)
    return False


def pick_ctl(W, want):
    tries = ["systemd", "docker", "emu"] if want == "auto" else [want]
    for k in tries:
        if k == "emu": return "emu"
        try:
            if k == "docker":
                d = os.path.join(W, "img"); os.makedirs(d, exist_ok=True)
                open(d + "/Dockerfile", "w").write("FROM ubuntu:24.04\nRUN apt-get update -qq && apt-get install -y -qq libnuma1 libelf1t64 libdrm2 libdrm-amdgpu1 libgomp1 libatomic1 zlib1g libzstd1 > /dev/null\n")
                r = sh("docker", "build", "-q", "-t", "hsq-img", d, timeout=900); log("docker build", r.returncode, r.stdout[-300:].strip())
                if r.returncode: continue
            c = Ctl(k, W); c.start(["sleep", "30"], {}, os.path.join(W, "out", "ctl_%s.log" % k)); time.sleep(2)
            got = c.set("0.5"); got2 = c.set("max"); ok = str(got).startswith("50000 ") and str(got2).startswith("max"); log("ctl", k, "cpu.max:", got, "/", got2, "ok" if ok else "NOT usable"); c.stop()
            if ok: return k
        except Exception as e:
            log("ctl", k, "failed:", type(e).__name__, str(e)[:300])
    sys.exit("no quota control")


def main():
    ap = argparse.ArgumentParser(); A = ap.add_argument
    A("--work"); A("--ctl", default="auto"); A("--gfx"); A("--arms"); A("--models", default="q59,g26"); A("--rounds", type=int, default=3); A("--modeldir"); A("--patched"); A("--base"); A("--emu-check", action="store_true"); A("--n", type=int, default=256)
    a = ap.parse_args(); W = os.path.abspath(a.work); O = os.path.join(W, "out"); os.makedirs(O, exist_ok=True)
    kind = pick_ctl(W, a.ctl); log("quota control:", kind)
    B = os.path.join(W, "bundle"); tgz = os.path.join(W, "b.tgz")
    if not os.path.isdir(B):
        fetch(REL % a.gfx, tgz, SHA[a.gfx]); os.makedirs(B); subprocess.run(["tar", "xzf", tgz, "-C", B], check=True); os.remove(tgz)
    BD = os.path.dirname(next(p for p in glob.glob(B + "/**/llama-server", recursive=True) if os.path.isfile(p)))
    MD = a.modeldir or os.path.join(W, "models")
    for m in a.models.split(","):
        os.makedirs(os.path.join(MD, m), exist_ok=True)
        for u, f, sz, h in FILES[m]: fetch(u + f, os.path.join(MD, m, f), h, sz)
    shim = os.path.join(W, "hipshim.so"); shutil.copy(os.path.join(HERE, "hipshim.so"), shim)
    rows = open(os.path.join(O, "rows.jsonl"), "a"); bad = 0
    for m in a.models.split(","):
        f = [os.path.join(MD, m, x[1]) for x in FILES[m]]
        args = ["-m", f[0]] + COMMON + EXTRA[m] + (["--model-draft", f[1]] if len(f) > 1 else [])
        arms = [(x, kind) for x in a.arms.split(",")]
        if a.emu_check and kind != "emu" and m == "q59": arms += [("OFF", "emu"), ("BLOCK", "emu")]
        for r in range(a.rounds):
            for i in range(len(arms)):
                arm, k = arms[(i + r) % len(arms)]
                d = BD; env = {"LD_LIBRARY_PATH": BD}
                if m == "g26": env.update(LLAMA_GRAMMAR_INDEX="1", LLAMA_GRAMMAR_TILES="1")
                if arm.startswith("P_") or arm == "BASE":
                    d = a.base if arm == "BASE" else a.patched; env["LD_LIBRARY_PATH"] = d + ":" + BD
                if arm == "BLOCK": env.update(LD_PRELOAD=shim, HIPSHIM_DEVFLAGS="4")
                if arm == "P_BLOCK": env["GGML_CUDA_HOST_SYNC"] = "block"
                lp = os.path.join(O, "srv_%s_%s_%s_r%d.log" % (m, arm, k, r)); c = Ctl(k, W); t = time.time()
                try:
                    c.start([os.path.join(d, "llama-server")] + args, env, lp)
                    if not healthy(c, lp): log("NO SERVER", m, arm, k, r, sh("tail", "-3", lp).stdout[-600:]); bad += 1; continue
                    c.ready(); c.set("max"); chat(WARM, 64); load = time.time() - t; s = []
                    for j, p in enumerate(PROMPTS[:len(QUOTAS)]):
                        q = QUOTAS[(j + 3 * r) % len(QUOTAS)]; got = c.set(q); u, th = cpu_ns(c.pid), c.thr()
                        tm, h, wall = chat(p, a.n); du, dth = cpu_ns(c.pid) - u, c.thr() - th
                        row = dict(model=m, arm=arm, ctl=k, round=r, pos=j, quota=q, cpu_max=got, tps=tm["predicted_per_second"], n=tm["predicted_n"], pp_ms=tm["prompt_ms"], pn=tm["prompt_n"], draft=[tm.get("draft_n"), tm.get("draft_n_accepted")], wall=round(wall, 3), cpu_ms_tok=round(1000 * du / max(1, tm["predicted_n"]), 3), thr_pct=round(100 * dth / wall, 1), sha=h)
                        rows.write(json.dumps(row) + "\n"); rows.flush(); s.append("%s:%.1f" % (q, row["tps"]))
                    log(m, "r%d" % r, arm, k, "load %.0fs" % load, " ".join(s))
                except Exception as e:
                    log("FAIL", m, arm, k, r, type(e).__name__, str(e)[:300]); bad += 1
                finally:
                    c.stop()
    log("=== HSQ DONE bad=%d ===" % bad)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
