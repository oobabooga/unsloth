#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""on372.py WORK TAG [ROUNDS]: published ROCm package on gfx1151 Linux, GGML_HIP_MMQ_F16_WMMA=0, =1 and =0 again on top of the prompt kernels Studio sets there today, Qwen4, Gemma-4-26B, Qwen3.8-27B.
8K and 31K prompts, 200 tokens of text. Public files only, sha256 checked, no token. Result: out/SUMMARY.md, rows.json."""
import concurrent.futures as cf, hashlib, json, os, re, statistics as st, subprocess, sys, tarfile, time, traceback, urllib.request, zipfile
HERE = os.path.dirname(os.path.abspath(__file__)); W = os.path.abspath(sys.argv[1]); NEW = sys.argv[2]; OLD = "b13171-mix-036ab38"; WIN = os.name == "nt"; O = os.path.join(W, "out"); M = os.path.join(W, "m"); PORT = 18461; T0 = time.time(); void, rows = [], []
REL = "https://github.com/unslothai/llama.cpp/releases/download/%s/"; PK = "app-%s-windows-x64-rocm-gfx1151.zip" if WIN else "app-%s-linux-x64-rocm-gfx1151.tar.gz"; HF = "https://huggingface.co/unsloth/"
GR, QR, SR = "gemma-4-26B-A4B-it-GGUF/resolve/c099eb48e663fd284577b04978a94ffccb261841/", "Qwen4-35B-A3B-GGUF/resolve/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-Q4_K_XL/", "Qwen3.8-27B-GGUF/resolve/4af51b3542f775b0a8e4b310bfb3f17e01c306c9/"
GG = [(GR + "gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf", "ef728c8e0c337fd1067b947af006e38a9ef2419e56feced4fd29b4bf0636e30c"), (GR + "mtp-gemma-4-26B-A4B-it.gguf", "6326fb9f5e487aa8dcdd313a091e3c67724cb2a666ec3b7d2895b5b26d93ed1b"),
      (QR + "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", "df7f699db92f4950ec820c89925eb40d912ea6a4c3f0388610b37ffe8a9421e6"), (QR + "Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf", "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4"),
      (SR + "Qwen3.8-27B-UD-Q4_K_XL.gguf", "2a5f3565f39cf885103da591182c1266da64745737b42b452fd3e675369f1211")]
PL = json.load(open(HERE + "/plans.json")); TX = json.load(open(HERE + "/prompts.json", encoding="utf-8"))["rounds"]; SW = "GGML_HIP_MMQ_F16_WMMA"; LINE = re.compile("fp16 WMMA for the (dense|routed) prompt GEMMs"); MS = ["qwen4", "gemma4", "qwen38"]; seen = {}
ARMS = {"off": ("new", "0"), "on": ("new", "1"), "off again": ("new", "0")}
UA = {"User-Agent": "bench-fetch/1.0"}


def log(*a):
    print("[%5ds]" % (time.time() - T0), *a, flush=True)


def fetch(url, dst, sha):
    for _ in range(4):
        try:
            h = hashlib.sha256()
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=300) as r, open(dst, "wb") as f:
                for b in iter(lambda: r.read(1 << 22), b""):
                    f.write(b); h.update(b)
            if h.hexdigest() == sha:
                return
            log("sha256 differs", url)
        except Exception as e:  # noqa: BLE001
            log("retry", url, repr(e)[:200])
        time.sleep(20)
    raise RuntimeError("download " + url)


def pkg(tag, d):
    n = PK % tag; s = json.load(urllib.request.urlopen(urllib.request.Request(REL % tag + "llama-prebuilt-sha256.json", headers=UA), timeout=120))["artifacts"][n]["sha256"]
    a = os.path.join(M, n); fetch(REL % tag + n, a, s); (zipfile.ZipFile(a) if WIN else tarfile.open(a)).extractall(d); e = "llama-server" + (".exe" if WIN else "")
    return next(os.path.join(r, e) for r, _, f in os.walk(d) if e in f)


def chat(text, n=8):
    b = {"messages": [{"role": "user", "content": text}], "max_tokens": n, "temperature": 0, "top_p": 1, "seed": 1, "logprobs": True}
    j = json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:%d/v1/chat/completions" % PORT, json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=1200))
    return dict(j["timings"], tk=[y["token"] for y in ((j["choices"][0].get("logprobs") or {}).get("content") or [])])


def start(exe, arm, r, mod):
    b, sw = ARMS[arm]; pl = PL[mod]; e = {k: v for k, v in os.environ.items() if not k.startswith(("GGML_", "LLAMA_"))}; e.update(pl["env"]); d = os.path.dirname(exe[b])
    if sw is not None:
        e[SW] = sw
    if WIN:
        e.pop("CUDA_VISIBLE_DEVICES", None); e.pop("ROCR_VISIBLE_DEVICES", None); e["PATH"] = d + os.pathsep + e.get("PATH", "")
    else:
        e["LD_LIBRARY_PATH"] = d
    lf = os.path.join(O, "srv_%s_%s_%d.log" % (mod, arm.replace(" ", "_"), r)); argv = [os.path.join(M, x[1:]) if x[0] == "@" else x for x in pl["argv"]]
    p = subprocess.Popen([exe[b]] + argv + ["--host", "127.0.0.1", "--port", str(PORT)], stdout=open(lf, "w"), stderr=subprocess.STDOUT, env=e, cwd=d)
    try:
        for _ in range(900):
            if p.poll() is not None:
                raise RuntimeError("server exit %s" % p.poll())
            try:
                if json.load(urllib.request.urlopen("http://127.0.0.1:%d/health" % PORT, timeout=3)).get("status") == "ok":
                    break
            except Exception:  # noqa: BLE001
                pass
            time.sleep(0.5)
        x, y, z = TX[r % len(TX)], TX[(r + 2) % len(TX)], TX[(r + 1) % len(TX)]; q = "\n\nReply with one word."
        chat("The history of the printing press shows how a single technical change can reshape a society. Summarize this in one sentence.")
        for s, t, n in (("pp8k", x["pp8k"] + q, 8), ("pp32k", "Long reading %d: two chapters follow.\n\n" % r + y["d16k"] + "\n\n" + x["d16k"] + q, 8),
                        ("pp32k2", "Second long reading %d: two more chapters follow.\n\n" % r + z["d16k"] + "\n\n" + y["d16k"] + q, 8), ("decode", y["pp8k"] + "\n\nRetell this chapter in your own words.", 200)):
            m = chat(t, n); rows.append({"model": mod, "ms": m["predicted_ms"] / max(1, m["predicted_n"] - (m.get("draft_n_accepted") or 0)), "arm": arm, "round": r, "cell": s, "n": m["prompt_n"], "pps": m["prompt_per_second"], "dps": m["predicted_per_second"], "tk": m["tk"]})
            log(mod, arm, r, s, m["prompt_n"], "%.1f prompt, %.1f decode tok/s" % (m["prompt_per_second"], m["predicted_per_second"]))
    except Exception as x:  # noqa: BLE001
        void.append("%s round %s: %r" % (arm, r, x)); log(traceback.format_exc()[-600:])
    p.terminate()
    try:
        p.wait(90)
    except subprocess.TimeoutExpired:
        p.kill(); p.wait()
    time.sleep(3); t = open(lf, errors="replace").read(); hit = sorted(set(LINE.findall(t))); seen.setdefault((mod, arm), []).append(" + ".join(hit) or "none")
    if hit and sw != "1":
        void.append("%s %s round %d: the kernel ran without the switch" % (mod, arm, r))
    if "ROCm0" not in t:
        void.append("%s round %d: no ROCm device in the log" % (arm, r))


def main():
    [os.makedirs(x, exist_ok=True) for x in (O, M)]
    with cf.ThreadPoolExecutor(4) as ex:
        g = [ex.submit(fetch, HF + n, os.path.join(M, n.split("/")[-1]), s) for n, s in GG]; exe = {"new": ex.submit(pkg, NEW, os.path.join(W, "new")).result()}; [x.result() for x in g]
    log("files ready"); A = list(ARMS)
    for r in range(int(sys.argv[3]) if len(sys.argv) > 3 else 3):
        for mod in MS:
            for i in range(3):
                start(exe, A[(i + r) % 3], r, mod)
        json.dump(rows, open(O + "/rows.json", "w"))
    L = ["# %s, GGML_HIP_MMQ_F16_WMMA on top of today's prompt kernels, gfx1151 ROCm Linux" % NEW, "void: %s" % void, "", "tok/s (writing also ms per step), median (min to max), percent against the mean of off and off again", "| model, cell | " + " | ".join(A) + " |", "|---|" + "---|" * 3]
    for mod in MS:
        for s in ("pp8k", "pp32k", "pp32k2", "decode"):
            v = {x: [z["ms" if s == "decode" else "pps"] for z in rows if z["model"] == mod and z["arm"] == x and z["cell"] == s] or [float("nan")] for x in A}; m = {x: st.median(v[x]) for x in A}; b = (m["off"] + m["off again"]) / 2
            L.append("| %s %s | " % (mod, s + " ms/step" if s == "decode" else s) + " | ".join("%.2f (%.2f to %.2f) %+.1f%%" % (m[x], min(v[x]), max(v[x]), 100 * ((b / m[x] if s == "decode" else m[x] / b) - 1)) for x in A) + " |")
    L += ["", "kernels in the log: " + "; ".join("%s %s: %s" % (*k, ", ".join(v)) for k, v in seen.items() if k[1] == "on")]
    k = {(z["model"], z["arm"], z["round"], z["cell"]): z["tk"] for z in rows}
    L += ["same reply as off: " + "; ".join("%s %s %d of %d" % (mod, x, sum(k.get((mod, x, r, c)) == t for (mm, a, r, c), t in k.items() if mm == mod and a == "off"), sum(1 for q in k if q[0] == mod and q[1] == "off")) for mod in MS for x in ("on", "off again"))]
    open(O + "/SUMMARY.md", "w").write("\n".join(L) + "\n"); print("\n".join(L), flush=True)


if __name__ == "__main__":
    try:
        main()
    finally:
        if not os.path.exists(O + "/SUMMARY.md"):
            os.makedirs(O, exist_ok=True); open(O + "/SUMMARY.md", "w").write("void: %s\n" % (void or ["no result"]))
