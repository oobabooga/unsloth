#!/usr/bin/env python3
"""Lowest free HIP memory while llama-server runs Studio's Gemma-4-26B MTP launch, at the --fit-target this checkout picks.

A holder process keeps all but N MiB of the GPU and samples hipMemGetInfo. Observes only. Stdlib only, Linux.
"""
import argparse, ctypes, json, os, re, socket, subprocess, sys, threading, time, urllib.request
from pathlib import Path

HF = "https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF/resolve/main/"
Q3, Q4 = "gemma-4-26B-A4B-it-UD-Q3_K_XL.gguf", "gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf"
MTP, MM = "mtp-gemma-4-26B-A4B-it.gguf", "mmproj-F16.gguf"
Q8 = ["--cache-type-k", "q8_0", "--cache-type-v", "q8_0"]
# name, model, free MiB, ctx, slots, extra
SCEN = [
    ("q3_16g_r1", Q3, 14484, 172288, 2, []),
    ("q3_16g_r2", Q3, 14484, 172288, 2, []),
    ("q4_16g", Q4, 14484, 134656, 2, []),
    ("q4_12g", Q4, 11000, 142080, 1, Q8),
]


def holder(target_mib):
    h = ctypes.CDLL("libamdhip64.so.7") if Path(os.environ["BUNDLE"], "libamdhip64.so.7").exists() else ctypes.CDLL("libamdhip64.so")
    def info():
        f, t = ctypes.c_size_t(), ctypes.c_size_t()
        rc = h.hipMemGetInfo(ctypes.byref(f), ctypes.byref(t))
        if rc:
            raise RuntimeError(f"hipMemGetInfo {rc}")
        return f.value >> 20, t.value >> 20
    free, total = info()
    print(json.dumps({"start_free": free, "total": total}), flush=True)
    for step in (512, 64, 16):
        while info()[0] - step >= target_mib:
            p = ctypes.c_void_p()
            rc = h.hipMalloc(ctypes.byref(p), ctypes.c_size_t(step << 20))
            if rc:
                break
            h.hipMemset(p, 1, ctypes.c_size_t(step << 20))
            h.hipDeviceSynchronize()
    print(json.dumps({"ready_free": info()[0]}), flush=True)
    low = [10**9]
    def poll():
        while True:
            low[0] = min(low[0], info()[0])
            time.sleep(0.02)
    threading.Thread(target=poll, daemon=True).start()
    for line in sys.stdin:
        if line.strip() == "reset":
            low[0] = 10**9
            time.sleep(0.1)
        print(json.dumps({"low": low[0], "now": info()[0]}), flush=True)


def fetch(url, dest):
    if not dest.exists():
        subprocess.run(["curl", "-sSfL", "--retry", "5", "-o", str(dest) + ".part", url], check=True)
        os.replace(str(dest) + ".part", dest)
    return dest


def post(base, payload, timeout=1500):
    r = urllib.request.Request(base + "/completion", json.dumps(payload).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=timeout) as x:
        return json.loads(x.read())


def prompt(n, seed):
    out, x = [], seed
    while len(out) < n * 0.72:
        x = (x * 1103515245 + 12345) & 0x7FFFFFFF
        out.append(("river stone market engine garden letter winter copper signal bridge history method"
                    " window planet doctor yellow").split()[x >> 8 & 15] + ("." if x % 11 == 0 else ""))
    return "<start_of_turn>user\nSummarise this text, then write a long story from it.\n" + " ".join(out) + "\n<end_of_turn>\n<start_of_turn>model\n"


def run(bundle, cache, env, sc, ft, log):
    name, model, free_mib, ctx, slots, extra = sc
    hp = subprocess.Popen([sys.executable, "-u", __file__, "--holder", str(free_mib)], env=env, text=True,
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    ask = lambda w: (hp.stdin.write(w + "\n"), hp.stdin.flush(), json.loads(hp.stdout.readline()))[2]
    res = {"fit_target": ft}
    proc = None
    try:
        res.update(json.loads(hp.stdout.readline())); res.update(json.loads(hp.stdout.readline()))
        s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close()
        cmd = [str(bundle / "llama-server"), "-m", str(cache / model), "--port", str(port), "--parallel", str(slots),
               "--flash-attn", "on", "--no-context-shift", "-c", str(ctx), "--ubatch-size", "2048", "--cache-ram", "8192",
               "--fit", "on", "--metrics", "--kv-unified", "--fit-target", str(ft), "--jinja", "--verbosity", "4",
               "--model-draft", str(cache / MTP), "--spec-type", "draft-mtp", "--spec-draft-n-max", "2",
               "--spec-draft-n-ubatch", "2", "--mmproj", str(cache / MM), "--no-mmproj-offload",
               "--ctx-checkpoints", "4", "--moe-cache-mib", "auto", *extra]
        ask("reset")
        t0 = time.time()
        with open(log, "w") as lf:
            proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env, cwd=str(bundle))
        base = f"http://127.0.0.1:{port}"
        ok = False
        while time.time() - t0 < 600 and proc.poll() is None:
            try:
                with urllib.request.urlopen(base + "/health", timeout=2) as r:
                    ok = r.status == 200
            except Exception:
                pass
            if ok:
                break
            time.sleep(0.5)
        res["ready"], res["load_s"] = ok, round(time.time() - t0, 1)
        res["after_load"] = ask("")
        res["cases"] = []
        for i, n in enumerate((40, 4096, 8192, 16384, 32768) if ok else ()):
            try:
                t = post(base, {"prompt": prompt(n, 7 + i), "n_predict": 200, "temperature": 0, "ignore_eos": True, "cache_prompt": False})["timings"]
                row = {"n": n, "prompt_n": t["prompt_n"], "pp_tps": round(t["prompt_per_second"], 1), "tg_tps": round(t["predicted_per_second"], 1)}
            except Exception as e:
                row = {"n": n, "error": repr(e)[:300]}
            row["low_so_far"] = ask("")["low"]
            res["cases"].append(row)
            if proc.poll() is not None:
                break
        if ok and slots == 2 and proc.poll() is None:
            errs = []
            def one(k):
                try:
                    post(base, {"prompt": prompt(9000, 90 + k), "n_predict": 200, "temperature": 0, "ignore_eos": True})
                except Exception as e:
                    errs.append(repr(e)[:300])
            ts = [threading.Thread(target=one, args=(k,)) for k in range(2)]
            [x.start() for x in ts]; [x.join() for x in ts]
            res["two_slots_errors"] = errs
        res["alive"] = proc.poll() is None
        res["lowest_free"] = ask("")["low"]
    finally:
        if proc and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(30)
            except subprocess.TimeoutExpired:
                proc.kill(); proc.wait()
        if proc:
            time.sleep(2)
            try:
                res["free_after_stop"] = ask("")["now"]
            except Exception:
                pass
        hp.kill(); hp.wait()
    text = Path(log).read_text(errors="replace")
    res["log"] = [l[:300] for l in text.splitlines() if re.search(r"moe.?cache|fit.*(target|free|margin)|ROCm0.*buffer size|n_ctx_seq|out of memory|graph.*(captur|record|slot)", l, re.I)][:70]
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--holder", type=int)
    ap.add_argument("--state"); ap.add_argument("--checkout", type=Path); ap.add_argument("--out", type=Path)
    ap.add_argument("--release", default="b13656-mix-852f67f")
    a, _ = ap.parse_known_args()
    if a.holder:
        return holder(a.holder)
    src = (a.checkout / "studio/backend/core/inference/llama_cpp.py").read_text(encoding="utf-8")
    m = re.search(r"^_GEMMA_ROCM_FIT_TARGET_MIB = (\d+)", src, re.M)
    ft = int(m[1]) if m and "or _gemma_rocm_fit_target_argv(" in src else 512
    cache = Path(os.environ.get("AMD_CI_WORK") or a.out.parent.parent) / "gemma_cache"
    cache.mkdir(parents=True, exist_ok=True)
    bundle = cache / "bundle"
    if not bundle.exists():
        arc = fetch(f"https://github.com/unslothai/llama.cpp/releases/download/{a.release}/app-{a.release}-linux-x64-rocm-gfx1151.tar.gz", cache / "b.tar.gz")
        bundle.mkdir(); subprocess.run(["tar", "xzf", str(arc), "-C", str(bundle)], check=True)
    exe = next(bundle.rglob("llama-server")); bdir = exe.parent
    env = dict(os.environ, BUNDLE=str(bdir), LD_LIBRARY_PATH=f"{bdir}:{os.environ.get('LD_LIBRARY_PATH', '')}")
    obs = {"state": a.state, "release": a.release, "fit_target": ft, "scenarios": {}}
    lst = subprocess.run([str(exe), "--list-devices"], env=env, cwd=str(bdir), capture_output=True, text=True, timeout=120)
    obs["devices"] = (lst.stdout + lst.stderr)[-1500:]
    for f in (MTP, MM, Q3, Q4):
        fetch(HF + f, cache / f)
    for sc in SCEN:
        try:
            r = run(bdir, cache, env, sc, ft, a.out.parent / f"{a.state}_{sc[0]}.log")
        except Exception as e:
            r = {"error": repr(e)[:500]}
        obs["scenarios"][sc[0]] = r
        print(a.state, sc[0], json.dumps({k: v for k, v in r.items() if k != "log"}), flush=True)
        a.out.write_text(json.dumps(obs, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
