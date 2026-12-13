#!/usr/bin/env python3
"""unslothai/unsloth#23140 repro matrix: Qwen4-35B-A3B UD-IQ4_XS raw /completion, 12-token prompt, per build x placement.

Builds (Windows): SVK = Studio b13146-mix-b2e591c windows-x64-vulkan (the reporter's build), SHIP = Studio b13146 rocm-gfx1151,
UVK = upstream ggml-org b13171 win-vulkan-x64, UHIP = upstream b13171 win-rocm-10.0-x64 (the reporter's second build).
Linux: SCPU = Studio b13146 linux-x64-cpu (CPU kernels only).
Placements: gpu (-ngl 999), cpu (--device none -ngl 0), cmoe (experts on CPU, the spill a 16 GB iGPU budget forces), ngl20,
lazy (--load-mode mmap --lazy-mode on), otcpu (--load-mode none -ot per_layer_token_embd=CPU).
Garbage = the reporter's signature: output made of token ids 0..19 (ASCII !"#$%&'()*+,-./01234) with no letters.
Anonymous downloads only, sha256 checked. Writes only under --work.
"""
import argparse, hashlib, json, os, re, shutil, socket, subprocess, sys, time, urllib.request, zipfile, tarfile
from pathlib import Path

WIN = os.name == "nt"
EXE = ".exe" if WIN else ""
T0 = time.time()
PROMPT = "Explain how a bicycle works in three short sentences.\n"
REV = "3260a77d6f04ad2a5b227b1915b6a1d148140fad"
HF = f"https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/{REV}/"
SHARDS = [
    ("UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf", "9ac1d6d207656af457571f7acd06896f0af1a71c40cd14ea1c99d2c1d2bd1832"),
    ("UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf", "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4"),
]
S = "https://github.com/unslothai/llama.cpp/releases/download/b13146-mix-b2e591c/"
U = "https://github.com/ggml-org/llama.cpp/releases/download/b13171/"
BUILDS = {
    "SVK":  (S + "app-b13146-mix-b2e591c-windows-x64-vulkan.zip", "5eb82f5548c4dac4eaf7bbd372a7a3ed8b8652208103678e9a4fa548e5d4a27c"),
    "SHIP": (S + "app-b13146-mix-b2e591c-windows-x64-rocm-gfx1151.zip", "4b8163a5e9dd62042178179751128115373bcf4d9e6b6ff4f5a3f5724cccc9a3"),
    "UVK":  (U + "llama-b13171-bin-win-vulkan-x64.zip", "71436f810fce3195ce5f90603184cc14da31f5401c60d1624ef8c723ff74a0cd"),
    "UHIP": (U + "llama-b13171-bin-win-rocm-10.0-x64.zip", "75b04c93683dc9c6389e926721102867857aed4e330b74b218badda69c8c64a9"),
    "SCPU": (S + "app-b13146-mix-b2e591c-linux-x64-cpu.tar.gz", "b38e643af0bc352e07d34569f9f8ce0bceb230da5249d65fb244954e80a1fb4a"),
}
CONFIGS = {
    "gpu":   ["-ngl", "999"],
    "cpu":   ["--device", "none", "-ngl", "0"],
    "cmoe":  ["-ngl", "999", "-cmoe"],
    "ngl20": ["-ngl", "20"],
    "lazy":  ["-ngl", "999", "--load-mode", "mmap", "--lazy-mode", "on"],
    "otcpu": ["-ngl", "999", "--load-mode", "none", "-ot", "per_layer_token_embd=CPU"],
}
GARB = set("!\"#$%&'()*+,-./01234")


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')} +{int(time.time() - T0)}s]", *a, flush=True)


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def fetch(url, dest, want):
    dest = Path(dest); dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and sha256(dest) == want:
        return True
    for _ in range(3):
        r = subprocess.run(["curl", "-fL", "--retry", "8", "--retry-delay", "10", "-sS", "-o", str(dest), url],
                           capture_output=True, text=True, encoding="utf-8", errors="replace")
        if r.returncode == 0 and sha256(dest) == want:
            return True
        log("DL_BAD", dest.name, r.returncode, r.stderr[-300:])
    return False


def find_exe(root, name):
    for dp, _, fs in os.walk(root):
        if name + EXE in fs:
            return Path(dp) / (name + EXE)
    return None


def env_for(bindir, extra=None):
    e = dict(os.environ)
    for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "GH_TOKEN", "GITHUB_TOKEN"):
        e.pop(k, None)
    e.update(extra or {})
    if WIN:
        e["PATH"] = str(bindir) + os.pathsep + e.get("PATH", "")
    else:
        e["LD_LIBRARY_PATH"] = str(bindir)
    return e


def free_port():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close(); return p


def post(port, body, timeout=900):
    req = urllib.request.Request(f"http://127.0.0.1:{port}/completion", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", "replace"))


def classify(text):
    t = [c for c in text if not c.isspace()]
    if not t:
        return "EMPTY"
    g = sum(c in GARB for c in t) / len(t)
    letters = sum(c.isalpha() for c in t) / len(t)
    return "GARBAGE" if g > 0.8 and letters < 0.05 else ("OK" if letters > 0.5 else "ODD")


KEEP = re.compile(r"load_backend|system_info|model buffer size|KV buffer size|compute buffer size|graph splits|offloaded \d+|"
                  r"ggml_vulkan: \d|ROCm devices|Device \d+:|load_mode|lazy|prefetch|using device|fit|error|failed|abort|assert", re.I)


def run_one(work, arm, srv, cfg, model, extra_env=None, ctx=8192):
    out = work / "out"
    tag = f"{arm}_{cfg}"
    port = free_port()
    cmd = [str(srv), "-m", str(model), "--host", "127.0.0.1", "--port", str(port), "-c", str(ctx), "--no-webui",
           "-t", str(len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else max(4, (os.cpu_count() or 8) // 2))] + CONFIGS[cfg]
    err_f = out / f"server_{tag}.log"
    log("RUN", tag, " ".join(cmd[1:]))
    t = time.time()
    with open(err_f, "wb") as ef:
        p = subprocess.Popen(cmd, env=env_for(srv.parent, extra_env), stdin=subprocess.DEVNULL, stdout=ef, stderr=subprocess.STDOUT)
    res = {"arm": arm, "cfg": cfg, "argv": cmd[1:], "env": extra_env or {}}
    try:
        ok = False
        while time.time() - t < 900:
            if p.poll() is not None:
                break
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as r:
                    if r.status == 200:
                        ok = True; break
            except Exception:
                pass
            time.sleep(2)
        res["load_s"] = round(time.time() - t, 1)
        if not ok:
            res["status"] = f"NO_SERVER rc={p.poll()}"
        else:
            r1 = post(port, {"prompt": PROMPT, "n_predict": 40, "temperature": 0.2, "seed": 1})
            r2 = post(port, {"prompt": PROMPT, "n_predict": 24, "temperature": 0.0, "n_probs": 3})
            res["text_t02"] = r1.get("content", "")
            res["text_greedy"] = r2.get("content", "")
            probs = r2.get("completion_probabilities") or []
            res["probs_first"] = probs[:3]
            res["timings"] = r2.get("timings", {})
            res["status"] = classify(res["text_t02"] + res["text_greedy"])
    except Exception as e:
        res["status"] = f"ERROR {type(e).__name__}: {e}"[:300]
    finally:
        try:
            p.terminate(); p.wait(30)
        except Exception:
            p.kill()
    txt = err_f.read_text(encoding="utf-8", errors="replace")
    res["log"] = [ln.strip()[:220] for ln in txt.splitlines() if KEEP.search(ln)][:60]
    log("RESULT", tag, res.get("status"), repr((res.get("text_greedy") or "")[:80]))
    with open(out / "results.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps(res) + "\n")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--plan", default="")
    ap.add_argument("--model-dir", default="")
    a = ap.parse_args()
    work = Path(a.work); (work / "out").mkdir(parents=True, exist_ok=True)
    plan = a.plan or ("SVK:gpu,cpu,cmoe,ngl20,lazy,otcpu;UVK:gpu,cpu,cmoe;UHIP:gpu,cpu,cmoe;SHIP:gpu,cmoe" if WIN else "SCPU:cpu")
    steps = [(x.split(":")[0], x.split(":")[1].split(",")) for x in plan.split(";") if x]
    mdir = Path(a.model_dir) if a.model_dir else work / "model"
    for rel, want in SHARDS:
        d = mdir / rel
        if not (a.model_dir and d.exists()):
            log("download", rel)
            if not fetch(HF + rel, d, want):
                log("FATAL model download"); return 2
    model = mdir / SHARDS[0][0]
    srvs = {}
    for arm in dict.fromkeys(s[0] for s in steps):
        url, want = BUILDS[arm]
        arc = work / "dl" / url.rsplit("/", 1)[1]
        if not fetch(url, arc, want):
            log("SKIP build", arm); continue
        dest = work / "bin" / arm
        if url.endswith(".zip"):
            zipfile.ZipFile(arc).extractall(dest)
        else:
            tarfile.open(arc).extractall(dest)
        srv = find_exe(dest, "llama-server")
        if srv is None:
            log("SKIP no llama-server in", arm); continue
        if not WIN:
            for f in srv.parent.iterdir():
                if f.is_file():
                    f.chmod(0o755)
        srvs[arm] = srv
        dlls = sorted(f.name for f in srv.parent.iterdir() if f.name.lower().startswith(("ggml", "libggml")))
        log("build", arm, srv, dlls)
        (work / "out" / f"bin_{arm}.txt").write_text("\n".join(dlls), encoding="utf-8")
        r = subprocess.run([str(srv), "--list-devices"], env=env_for(srv.parent), capture_output=True, timeout=120)
        (work / "out" / f"devices_{arm}.txt").write_bytes(r.stdout + b"\n---\n" + r.stderr)
    results = []
    for arm, cfgs in steps:
        if arm not in srvs:
            continue
        for c in cfgs:
            results.append(run_one(work, arm, srvs[arm], c, model))
    # forced lower CPU variant only when a CPU-only run garbled
    if any(r["cfg"] == "cpu" and r["status"] == "GARBAGE" for r in results):
        for arm in [r["arm"] for r in results if r["cfg"] == "cpu" and r["status"] == "GARBAGE"][:1]:
            src = srvs[arm].parent
            variants = [f for f in src.iterdir() if re.match(r"(lib)?ggml-cpu-.+\.(dll|so)$", f.name)]
            for keep in ("haswell", "x64", "sse42"):
                k = [f for f in variants if keep in f.name]
                if not k:
                    continue
                dst = work / "bin" / f"{arm}_{keep}"
                shutil.copytree(src, dst, dirs_exist_ok=True)
                for f in variants:
                    if f.name != k[0].name:
                        (dst / f.name).unlink(missing_ok=True)
                results.append(run_one(work, f"{arm}_{keep}", dst / srvs[arm].name, "cpu", model))
    summ = ["| build | placement | status | load s | greedy text (first 60 chars) |", "|---|---|---|---|---|"]
    for r in results:
        summ.append(f"| {r['arm']} | {r['cfg']} | {r['status']} | {r.get('load_s')} | {repr((r.get('text_greedy') or '')[:60])} |")
    (work / "out" / "summary.md").write_text("# i23140 repro matrix\n\n" + "\n".join(summ) + "\n", encoding="utf-8")
    print("\n".join(summ))
    return 0


if __name__ == "__main__":
    sys.exit(main())
