#!/usr/bin/env python3
"""Launch the published ROCm llama-server with the env this checkout's Studio picks for UD-IQ2_XXS and compare its
logprobs with a refill-off run and an all-on-GPU run."""
import argparse, json, math, os, re, socket, subprocess, sys, tarfile, time, urllib.request
from pathlib import Path


def fetch(url, dest):
    if not dest.exists():
        tmp = dest.with_name(dest.name + ".part")
        subprocess.run(["curl", "-sSfL", "--retry", "5", "-C", "-", "-o", str(tmp), url], check = True)
        tmp.replace(dest)
    return dest


def post(base, path, body, t = 900):
    r = urllib.request.Request(base + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout = t) as x:
        return json.load(x)


def serve(exe, model, extra, env_extra, prompts, log):
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    env = {**os.environ, "LD_LIBRARY_PATH": f"{exe.parent}:{os.environ.get('LD_LIBRARY_PATH', '')}", **env_extra}
    cmd = [str(exe), "-m", str(model), "--host", "127.0.0.1", "--port", str(port), "-c", "32768", "-np", "1", "-ngl", "99",
           "--flash-attn", "on", "--fit", "off", "--load-mode", "none", "-lv", "4", *extra]
    res = {"env": env_extra, "runs": [], "ready": False}
    with open(log, "w", encoding = "utf-8") as lf:
        p = subprocess.Popen(cmd, stdout = lf, stderr = subprocess.STDOUT, env = env, cwd = str(exe.parent))
        base = f"http://127.0.0.1:{port}"
        try:
            for _ in range(900):
                if p.poll() is not None:
                    break
                try:
                    if urllib.request.urlopen(base + "/health", timeout = 2).status == 200:
                        res["ready"] = True
                        break
                except Exception:
                    time.sleep(1)
            for q in prompts if res["ready"] else []:
                r = post(base, "/completion", {"prompt": q, "n_predict": 17, "temperature": 0, "n_probs": 40, "cache_prompt": False})
                cp = r["completion_probabilities"]
                res["runs"].append({"toks": [c["id"] for c in cp],
                                    "lp": [{str(x["id"]): x["logprob"] for x in c["top_logprobs"]} for c in cp],
                                    "n_prompt": r["timings"]["prompt_n"]})
        except Exception as e:
            res["error"] = repr(e)[:300]
        finally:
            p.terminate()
            try:
                p.wait(30)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
    text = Path(log).read_text(encoding = "utf-8", errors = "replace")
    res["rocm_buffer"] = bool(re.search(r"ROCm\d+ model buffer size", text))
    res["cache_lines"] = [x[:200] for x in text.splitlines() if "moe_cache" in x.lower() or "MoE cache" in x][:12]
    res["tail"] = text.splitlines()[-6:]
    return res


def cmp(a, b):
    n = same = flips = 0
    kl = []
    for x, y in zip(a["runs"], b["runs"]):
        for k in range(min(len(x["toks"]), len(y["toks"]))):
            p, q = x["lp"][k], y["lp"][k]
            n += 1
            same += p == q
            kl.append(sum(math.exp(v) * (v - q[i]) for i, v in p.items() if i in q))
            if x["toks"][k] != y["toks"][k]:
                flips += 1
                break
    return {"positions": n, "bit_identical": same, "mean_kl": sum(kl) / n if n else None,
            "max_kl": max(kl) if kl else None, "top1_flips": flips}


ap = argparse.ArgumentParser()
ap.add_argument("--state", required = True)
ap.add_argument("--checkout", required = True, type = Path)
ap.add_argument("--out", required = True, type = Path)
ap.add_argument("--release", default = "b13171-mix-036ab38")
a = ap.parse_args()
cache = Path(os.environ.get("AMD_CI_WORK") or a.out.parent) / "inkling_cache"
cache.mkdir(parents = True, exist_ok = True)
a.out.parent.mkdir(parents = True, exist_ok = True)
arc = fetch(f"https://github.com/unslothai/llama.cpp/releases/download/{a.release}/app-{a.release}-linux-x64-rocm-gfx1151.tar.gz", cache / "b.tgz")
bdir = cache / "bundle"
if not bdir.exists():
    tarfile.open(arc).extractall(bdir)
exe = next(p for p in bdir.rglob("llama-server") if p.is_file())
exe.chmod(0o755)
hf = "https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/main/Inkling-2-Mini-UD-%s.gguf"
model = fetch(hf % "IQ2_XXS", cache / "Inkling-2-Mini-UD-IQ2_XXS.gguf")

sys.path.insert(0, str(a.checkout / "studio" / "backend"))
import core.inference.llama_cpp as lc  # noqa: E402

CACHE = ["--cpu-moe", "--moe-cache-mib", "1500"]
SEED0 = {"LLAMA_MOE_CACHE_SEED": "0"}


def studio_env(m):
    env = {}
    lc._pin_opt_in_env([str(exe), "-m", str(m), *CACHE], env, architecture = "inkling2_loop", backend = "rocm", n_gpus = 1)
    return {k: v for k, v in env.items() if k in SEED0}


src = a.checkout / "studio/backend/core/inference"
text = "".join((src / f).read_text(encoding = "utf-8", errors = "replace") for f in ("offload_layout.py", "offload_planner.py"))
prompts = [text[i : i + 10000] for i in (0, 10000, 20000)] + [text[30000:80000]]
obs = {"state": a.state, "module": lc.__file__, "studio_env": studio_env(model)}


def go(tag, m, extra, env):
    r = serve(exe, m, extra, env, prompts, str(a.out.parent / f"{a.state}_{tag}.log"))
    print(tag, r["ready"], r.get("error"), flush = True)
    return r


R = {
    "studio": go("studio", model, CACHE, studio_env(model)),
    "studio2": go("studio2", model, CACHE, studio_env(model)),
    "refill_off": go("refill_off", model, CACHE, SEED0),
    "all_gpu": go("all_gpu", model, [], {}),
}
if a.state == "base":
    m3 = fetch(hf % "IQ3_XXS", cache / "Inkling-2-Mini-UD-IQ3_XXS.gguf")
    R["u_refill"] = go("u_refill", m3, CACHE, {})
    R["u_refill_off"] = go("u_refill_off", m3, CACHE, SEED0)
    m3.unlink()
pairs = [("studio", "studio2"), ("studio", "refill_off"), ("all_gpu", "studio"), ("all_gpu", "refill_off"), ("u_refill", "u_refill_off")]
obs["cmp"] = {f"{x} vs {y}": cmp(R[x], R[y]) for x, y in pairs if x in R}
obs["runs"] = {k: {**{i: j for i, j in v.items() if i != "runs"}, "n_prompt": [r["n_prompt"] for r in v["runs"]]} for k, v in R.items()}
a.out.write_text(json.dumps(obs, indent = 1), encoding = "utf-8")
print(json.dumps(obs["cmp"], indent = 1))
