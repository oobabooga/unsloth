#!/usr/bin/env python3
"""GGML_ALLOC_PLANS_COPIES off / on in a released llama.cpp package with a model split over two devices."""
import argparse, glob, json, os, random, re, shutil, socket, subprocess, sys, tarfile, time, urllib.request
from pathlib import Path

REL = "b13729-mix-2232914"
URL = f"https://github.com/unslothai/llama.cpp/releases/download/{REL}/app-{REL}-linux-x64-%s.tar.gz"
WORDS = ("river stone market lantern winter engine garden signal copper harbor window ladder orchard pencil "
         "mountain letter bridge candle forest kettle voyage thunder meadow village compass anchor barrel saddle").split()


def package(kind, root):
    d = Path(root) / kind
    if not (d / ".done").exists():
        d.mkdir(parents=True, exist_ok=True)
        t = d.with_suffix(".tgz")
        with urllib.request.urlopen(URL % kind, timeout=600) as r, open(t, "wb") as f:
            shutil.copyfileobj(r, f, 1 << 20)
        with tarfile.open(t) as tf:
            tf.extractall(d, filter="data")
        t.unlink()
        (d / ".done").write_text("")
    return next(p for p in d.rglob("llama-server") if p.is_file()).parent


def environment(bindir, plans, extra=None, trace=True):
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = f"{bindir}:{env.get('LD_LIBRARY_PATH', '')}"
    env["GGML_ALLOC_PLANS_COPIES"] = str(plans)
    if trace:
        env["GGML_ALLOC_PLANS_TRACE"] = "1"
    if env.get("AMD_CI_SPOOFED_DEVICES"):
        # the shim looks the real calls up behind itself: the runtime of the package must be in the global scope
        hip = sorted(glob.glob(f"{bindir}/**/libamdhip64.so*", recursive=True), key=len)
        if hip:
            env["LD_PRELOAD"] = f"{env['LD_PRELOAD']}:{hip[0]}"
    env.update(extra or {})
    return env


def text(seed, n):
    r = random.Random(seed)
    return " ".join(" ".join(r.choice(WORDS) for _ in range(9)).capitalize() + f" {r.randint(10, 999)}." for _ in range(n))


def gpu_mib():
    try:
        o = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
        return [int(x) for x in o.split()]
    except Exception:
        return None


def chat(bindir, model, plans, log, args, turns, extra_env=None):
    s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close()
    cmd = [str(bindir / "llama-server"), "-m", str(model), "--port", str(port), "-ngl", "99", "-fa", "on", "-sm", "layer",
           "--parallel", "1", "-fit", "off", "-lv", "4", *args]
    out = {"plans": plans, "cmd": cmd[1:], "turns": []}
    with open(log, "w") as f:
        p = subprocess.Popen(cmd, env=environment(bindir, plans, extra_env), stdout=f, stderr=subprocess.STDOUT)
        try:
            end = time.time() + 1500
            while True:
                if p.poll() is not None or time.time() > end:
                    out["error"] = f"no start, rc={p.poll()}"
                    break
                try:
                    if urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5).status == 200:
                        break
                except Exception:
                    time.sleep(1)
            msgs = []
            for i, n in enumerate(turns if "error" not in out else []):
                f.flush()
                before = Path(log).read_text(errors="replace").count("ggml_gallocr: new plan")
                msgs.append({"role": "user", "content": text(i, n) + "\nWhich words appear most often above? Answer in two sentences."})
                body = {"messages": msgs, "temperature": 0, "max_tokens": 96, "cache_prompt": True, "seed": 1,
                        "chat_template_kwargs": {"enable_thinking": False}}
                q = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
                a = json.load(urllib.request.urlopen(q, timeout=1200))
                reply, t = a["choices"][0]["message"].get("content") or "", a.get("timings", {})
                msgs.append({"role": "assistant", "content": reply})
                time.sleep(1)
                out["turns"].append({"prompt_n": t.get("prompt_n"), "prompt_tps": t.get("prompt_per_second"), "tg_tps": t.get("predicted_per_second"),
                                     "new_plans": Path(log).read_text(errors="replace").count("ggml_gallocr: new plan") - before, "reply": reply})
            out["mib"] = gpu_mib()
        except Exception as e:
            out["error"] = repr(e)
        finally:
            p.terminate()
            try:
                p.wait(60)
            except subprocess.TimeoutExpired:
                p.kill()
    l = Path(log).read_text(errors="replace")
    out["pipeline"] = "pipeline parallelism enabled" in l
    out["reallocs"] = re.findall(r"graph reallocs = +(\d+) +/ +(\d+)", l)
    out["new_plans"] = l.count("ggml_gallocr: new plan")
    out["buffers"] = re.findall(r"(\S+) model buffer size = +([\d.]+) MiB", l)
    out["tail"] = l[-2500:] if "error" in out else ""
    return out


def bench(bindir, model, plans, extra_env=None):
    cmd = [str(bindir / "llama-bench"), "-m", str(model), "-ngl", "99", "-fa", "on", "-p", "8192", "-n", "0", "-pg", "8192,1", "-pg", "512,128", "-r", "2", "-o", "json"]
    r = subprocess.run(cmd, env=environment(bindir, plans, extra_env, trace=False), capture_output=True, text=True, timeout=2400)
    out = {"plans": plans, "extra": extra_env or {}, "rc": r.returncode}
    try:
        out["tps"] = {f"{x['n_prompt']}+{x['n_gen']}": [round(v, 1) for v in x["samples_ts"]] for x in json.loads(r.stdout)}
    except Exception:
        out["error"] = r.stderr[-1500:]
    return out


def cuda(a):
    from huggingface_hub import hf_hub_download, snapshot_download
    os.makedirs("out", exist_ok=True)
    b = package("cuda12-portable", "/tmp/pkg")
    repo = "unsloth/Qwen4-35B-A3B-GGUF"
    m = Path(snapshot_download(repo, allow_patterns=["UD-IQ3_S/*"], local_dir="/tmp/m")) / "UD-IQ3_S/Qwen4-35B-A3B-UD-IQ3_S-00001-of-00002.gguf"
    d = hf_hub_download(repo, "MTP/mtp-Qwen4-35B-A3B-Q4_K.gguf", local_dir="/tmp/m")
    res = {"release": REL, "gpus": subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout, "chat": [], "bench": []}

    def save(k, x):
        res[k].append(x)
        Path("out/result.json").write_text(json.dumps(res, indent=1))
        y = {**x, "turns": [{**t, "reply": t["reply"][:40]} for t in x["turns"]]} if "turns" in x else x
        print(k, json.dumps(y), flush=True)
    off2 = {"GGML_CUDA_DISABLE_SHEXP_STREAM": "1", "GGML_CUDA_DISABLE_GDN_CONV_FUSION": "1"}
    for p in (0, 1, 1, 0):
        save("bench", bench(b, m, p))
    for i, p in enumerate((0, 1, 1, 0)):
        save("chat", chat(b, m, p, f"out/chat{i}_{p}.log", ["-c", "40960", "-md", d, "--spec-type", "draft-mtp", "-ngld", "99"], (520, 500, 500, 70)))
    for p in (0, 1):
        save("bench", bench(b, m, p, off2))


def rocm(a):
    here = "GGML_ALLOC_PLANS_COPIES" in (a.checkout / "ggml/src/ggml-backend.cpp").read_text(encoding="utf-8")
    cache = Path(os.environ.get("AMD_CI_WORK", "/tmp")) / "i23735"
    obs = {"switch_in_source": here, "release": REL, "runs": {}}
    b = package("rocm-gfx1151", cache)
    for name, url in (("Qwen3.5-0.8B", "https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF/resolve/main/Qwen3.5-0.8B-Q8_0.gguf"),
                      ("Qwen3-0.6B", "https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q8_0.gguf")):
        g = cache / Path(url).name
        if not g.exists():
            urllib.request.urlretrieve(url, g)
        log = a.out.parent / f"{a.state}_{name}.log"
        obs["runs"][name] = chat(b, g, int(here), log, ["-c", "32768", "--device", "ROCm0,ROCm1"], (520, 500, 500, 70))
    a.out.write_text(json.dumps(obs, indent=1), encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--state"); ap.add_argument("--checkout", type=Path); ap.add_argument("--out", type=Path)
    a, _ = ap.parse_known_args()
    rocm(a) if a.state else cuda(a)
