#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""onoff.py WORK NEWTAG: Gemma-4-26B UD-Q4_K_XL on gfx1151 ROCm (Linux or Windows). Published b13171-mix-036ab38 against a published newer package with GGML_HIP_FA_WMMA_512=0, =1 and =0 again.
8K and 31K prompts, 200 tokens of text, 3 starts per arm in turn. Public files only, sha256 checked, no token. Result: out/SUMMARY.md, rows.json."""
import concurrent.futures as cf, hashlib, json, os, re, statistics as st, subprocess, sys, tarfile, time, traceback, urllib.request, zipfile
HERE = os.path.dirname(os.path.abspath(__file__)); W = os.path.abspath(sys.argv[1]); NEW = sys.argv[2]; OLD = "b13171-mix-036ab38"; WIN = os.name == "nt"; O = os.path.join(W, "out"); M = os.path.join(W, "m"); PORT = 18461; T0 = time.time(); void, rows = [], []
REL = "https://github.com/unslothai/llama.cpp/releases/download/%s/"; PK = "app-%s-windows-x64-rocm-gfx1151.zip" if WIN else "app-%s-linux-x64-rocm-gfx1151.tar.gz"; HF = "https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF/resolve/c099eb48e663fd284577b04978a94ffccb261841/"
GG = [("gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf", "ef728c8e0c337fd1067b947af006e38a9ef2419e56feced4fd29b4bf0636e30c"), ("mtp-gemma-4-26B-A4B-it.gguf", "6326fb9f5e487aa8dcdd313a091e3c67724cb2a666ec3b7d2895b5b26d93ed1b")]
PL = json.load(open(HERE + "/plans.json")); TX = json.load(open(HERE + "/prompts.json", encoding="utf-8"))["rounds"]; SW = "GGML_HIP_FA_WMMA_512"; LINE = "GGML_HIP_FA_WMMA_512 launch "
ARMS = {"r142": ("old", None), "off": ("new", "0"), "on": ("new", "1"), "off again": ("new", "0")}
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


def start(exe, arm, r):
    b, sw = ARMS[arm]; pl = PL["r142" if b == "old" else "r15"]; e = {k: v for k, v in os.environ.items() if not k.startswith(("GGML_", "LLAMA_"))}; e.update(pl["env"]); d = os.path.dirname(exe[b])
    if sw is not None:
        e[SW] = sw
    if WIN:
        e.pop("CUDA_VISIBLE_DEVICES", None); e.pop("ROCR_VISIBLE_DEVICES", None); e["PATH"] = d + os.pathsep + e.get("PATH", "")
    else:
        e["LD_LIBRARY_PATH"] = d
    lf = os.path.join(O, "srv_%s_%d.log" % (arm.replace(" ", "_"), r)); argv = [os.path.join(M, x[1:]) if x[0] == "@" else x for x in pl["argv"]]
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
            m = chat(t, n); rows.append({"arm": arm, "round": r, "cell": s, "n": m["prompt_n"], "pps": m["prompt_per_second"], "dps": m["predicted_per_second"], "tk": m["tk"]})
            log(arm, r, s, m["prompt_n"], "%.1f prompt, %.1f decode tok/s" % (m["prompt_per_second"], m["predicted_per_second"]))
    except Exception as x:  # noqa: BLE001
        void.append("%s round %s: %r" % (arm, r, x)); log(traceback.format_exc()[-600:])
    p.terminate()
    try:
        p.wait(90)
    except subprocess.TimeoutExpired:
        p.kill(); p.wait()
    time.sleep(3); t = open(lf, errors="replace").read(); hit = LINE in t
    if hit != (sw == "1"):
        void.append("%s round %d: the new kernel's launch count is %s" % (arm, r, "there" if hit else "missing"))
    if "ROCm0" not in t:
        void.append("%s round %d: no ROCm device in the log" % (arm, r))


def main():
    [os.makedirs(x, exist_ok=True) for x in (O, M)]
    with cf.ThreadPoolExecutor(4) as ex:
        g = [ex.submit(fetch, HF + n, os.path.join(M, n), s) for n, s in GG]; a, b = ex.submit(pkg, OLD, os.path.join(W, "old")), ex.submit(pkg, NEW, os.path.join(W, "new")); exe = {"old": a.result(), "new": b.result()}; [x.result() for x in g]
    log("files ready"); A = list(ARMS)
    for r in range(int(sys.argv[3]) if len(sys.argv) > 3 else 3):
        for i in range(4):
            start(exe, A[(i + r) % 4], r)
        json.dump(rows, open(O + "/rows.json", "w"))
    L = ["# %s against %s, Gemma-4-26B UD-Q4_K_XL, gfx1151 ROCm %s" % (NEW, OLD, "Windows" if WIN else "Linux"), "void: %s" % void, "", "tok/s, median of the starts (min to max); percent against r142 / against off", "| cell | " + " | ".join(A) + " |", "|---|" + "---|" * 4]
    for s in ("pp8k", "pp32k", "pp32k2", "decode"):
        v = {x: [z["dps" if s == "decode" else "pps"] for z in rows if z["arm"] == x and z["cell"] == s] or [float("nan")] for x in A}; m = {x: st.median(v[x]) for x in A}
        L.append("| %s | " % s + " | ".join("%.1f (%.1f to %.1f) %+.1f%% / %+.1f%%" % (m[x], min(v[x]), max(v[x]), 100 * (m[x] / m["r142"] - 1), 100 * (m[x] / m["off"] - 1)) for x in A) + " |")
    k = {x: {(z["round"], z["cell"]): z["tk"] for z in rows if z["arm"] == x} for x in A}; o = k["off"]
    L += ["", "answers equal to off: " + "; ".join("%s %d of %d" % (x, sum(k[x].get(c) == t for c, t in o.items()), len(o)) for x in A)]
    open(O + "/SUMMARY.md", "w").write("\n".join(L) + "\n"); print("\n".join(L), flush=True)


if __name__ == "__main__":
    try:
        main()
    finally:
        if not os.path.exists(O + "/SUMMARY.md"):
            os.makedirs(O, exist_ok=True); open(O + "/SUMMARY.md", "w").write("void: %s\n" % (void or ["no result"]))
