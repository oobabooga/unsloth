#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""share.py WORK KIND TAG [--model FILE --draft FILE] [--package DIR] [--cuda-dir DIR] [--rounds 3] : a short question behind another chat's long prompt, LLAMA_SERVER_PROMPT_SHARE=25 (on) against 0 (off) and 0 again (off2).
KIND = win-cuda | win-rocm | win-vulkan | linux-rocm | linux-vulkan (rocm = gfx1151). Gemma-4-26B-A4B UD-Q4_K_XL with its MTP drafter and Studio's launch line, 4 chat slots. Published package, public files, sha256 checked, no token. Result: WORK/out/SUMMARY.md, rows.json.
LIMITS, written 2026-12-24 05:45 PST, before the first run:
 VOID  fewer than 3 complete rounds; the line of the switch missing in an on start or there with 25 in an off start; no graphics card in the log
 WAIT  first token of the short question behind the 48K prompt: on at most half of off (median)
 LOSS  first token of the long prompt with the question behind it (16K and 48K): on at most 5% later, or not more than the noise (off2 against off) + 1% where that is larger
 ALONE one chat alone (16K prompt, then a short question): first token of the 16K prompt at most 1% + noise later, same text in all starts; every request answered, all servers alive at the end"""
import argparse, concurrent.futures as cf, glob, hashlib, http.client, json, os, re, statistics as st, subprocess, sys, tarfile, threading, time, traceback, urllib.request, zipfile
P = argparse.ArgumentParser(); [P.add_argument(x) for x in ("work", "kind", "tag")]; [P.add_argument("--" + x) for x in ("model", "draft", "package", "cuda-dir")]; P.add_argument("--rounds", type=int, default=3); P.add_argument("--max-min", type=float, default=60); a = P.parse_args()
WIN = a.kind.startswith("win"); GPU = a.kind.split("-")[1]; UA = {"User-Agent": "bench-fetch/1.0"}
if a.tag == "latest": a.tag = json.load(urllib.request.urlopen(urllib.request.Request("https://api.github.com/repos/unslothai/llama.cpp/releases/latest", headers=UA), timeout=60))["tag_name"]; print("latest release:", a.tag, flush=True)
W = os.path.abspath(a.work); O = W + "/out"; M = W + "/m"; [os.makedirs(x, exist_ok=True) for x in (O, M)]; PORT = int(os.environ.get("SHARE_PORT", 18476)); T0 = time.time(); void, rows = [], []
REL = "https://github.com/unslothai/llama.cpp/releases/download/%s/" % a.tag; PK = {"win-cuda": "windows-x64-cuda13-newer.zip", "win-rocm": "windows-x64-rocm-gfx1151.zip", "win-vulkan": "windows-x64-vulkan.zip", "linux-rocm": "linux-x64-rocm-gfx1151.tar.gz", "linux-vulkan": "linux-x64-vulkan.tar.gz"}[a.kind]
HF = "https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF/resolve/c099eb48e663fd284577b04978a94ffccb261841/"; GG = [("gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf", "ef728c8e0c337fd1067b947af006e38a9ef2419e56feced4fd29b4bf0636e30c", a.model), ("mtp-gemma-4-26B-A4B-it.gguf", "6326fb9f5e487aa8dcdd313a091e3c67724cb2a666ec3b7d2895b5b26d93ed1b", a.draft)]
LINE = "--parallel 4 --flash-attn on --no-context-shift -c 262144 --cache-ram 8192 -ngl -1 --fit off --metrics --kv-unified --jinja --verbosity 4 --spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-n-ubatch 4 --reasoning on --ctx-checkpoints 2 --load-mode none".split() + ["--chat-template-kwargs", '{"preserve_thinking": false}'] + (["--ubatch-size", "1120", "--no-cache-idle-slots"] if GPU == "cuda" else [])
ENV = {"LLAMA_GRAMMAR_INDEX": "1", "LLAMA_GRAMMAR_TILES": "1", **({"GGML_CUDA_KEEPALIVE": "1"} if a.kind == "win-cuda" else {})}; ARMS = {"off": "0", "on": "25", "off2": "0"}; QS = ["Why is the sky blue? One sentence.", "What does a compiler do? One sentence.", "Why do leaves turn red in autumn? One sentence.", "What is a prime number? One sentence.", "Why does ice float on water? One sentence.", "What is an echo? One sentence."]


def log(*x): print("[%5ds]" % (time.time() - T0), *x, flush=True)
def notes(n, s): return "Read these notes and name the three most important points.\n" + "\n".join("Note %d: the depot at mile %d reported %d crates, %d late trucks and the weather code %d." % (i + 1, (i * 37 + s * 11) % 997, (i * 53 + s * 7) % 811, (i * 5 + s) % 13, (i * 91 + s * 3) % 463) for i in range(n))


def fetch(url, dst, sha):
    for _ in range(4):
        try:
            h = hashlib.sha256()
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=300) as r, open(dst, "wb") as f:
                for b in iter(lambda: r.read(1 << 22), b""): f.write(b); h.update(b)
            if h.hexdigest() == sha: return dst
            log("sha256 differs", url)
        except Exception as e: log("retry", url, repr(e)[:200])  # noqa: BLE001
        time.sleep(15)
    raise RuntimeError("download " + url)


def files():
    def model(n, s, p):
        if p:
            h = hashlib.sha256(); f = open(p, "rb"); [h.update(b) for b in iter(lambda: f.read(1 << 24), b"")]
            if h.hexdigest() != s: raise SystemExit("VOID: other sha256: " + p)
            return p
        d = os.path.join(M, n); return d if os.path.exists(d + ".ok") else (fetch(HF + n, d, s), open(d + ".ok", "w").close())[0]
    def pkg():
        if a.package: d = a.package
        else:
            n = "app-%s-%s" % (a.tag, PK); s = json.load(urllib.request.urlopen(urllib.request.Request(REL + "llama-prebuilt-sha256.json", headers=UA), timeout=120))["artifacts"][n]["sha256"]; z = fetch(REL + n, os.path.join(M, n), s); d = W + "/bin"; (zipfile.ZipFile(z) if WIN else tarfile.open(z)).extractall(d); os.remove(z)
        e = "llama-server" + (".exe" if WIN else ""); x = next(os.path.join(r, e) for r, _, f in os.walk(d) if e in f)
        if not a.package and not any(b"LLAMA_SERVER_PROMPT_SHARE" in open(q, "rb").read() for q in glob.glob(os.path.dirname(x) + "/*llama-server*") if os.path.isfile(q)): print("TOO EARLY: release %s does not have LLAMA_SERVER_PROMPT_SHARE, the new release is not out yet" % a.tag, flush=True); os._exit(4)
        return x
    with cf.ThreadPoolExecutor(3) as ex: x = pkg(); g = [ex.submit(model, *q) for q in GG]; return x, g[0].result(), g[1].result()


def ask(text, n, out):
    try:
        t0 = time.time(); c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=1500); c.request("POST", "/v1/chat/completions", json.dumps({"messages": [{"role": "user", "content": text}], "max_tokens": n, "temperature": 0, "top_k": 1, "seed": 1, "stream": True}), {"Content-Type": "application/json"}); r = c.getresponse(); s = ""
        if r.status != 200: raise RuntimeError("HTTP %d %s" % (r.status, r.read()[:200]))
        for l in r:
            if not l.startswith(b"data: {"): continue
            j = json.loads(l[6:])
            if j.get("error"): raise RuntimeError(str(j["error"])[:200])
            d = (j.get("choices") or [{}])[0].get("delta") or {}; x = (d.get("reasoning_content") or "") + (d.get("content") or "")
            if x: out.setdefault("first", time.time() - t0); s += x
            if j.get("timings"): out["n"] = j["timings"].get("prompt_n")
        out.update(end=time.time() - t0, text=hashlib.sha256(s.encode()).hexdigest()[:12]); s or out.update(err="empty reply")
    except Exception as e: out["err"] = repr(e)[:250]  # noqa: BLE001
    return out


def pair(x, y):
    p, q = {}, {}; t = threading.Thread(target=ask, args=(x, 24, p)); t.start(); time.sleep(0.4); ask(y, 24, q); t.join(); return p, q


def start(srv, m, d, arm, r):
    e = {k: v for k, v in os.environ.items() if not k.startswith(("LLAMA_", "GGML_"))}; e.update(ENV, LLAMA_SERVER_PROMPT_SHARE=ARMS[arm]); b = os.path.dirname(srv)
    if WIN: e["PATH"] = os.pathsep.join([b] + ([a.cuda_dir] if a.cuda_dir else []) + [e.get("PATH", "")])
    else: e["LD_LIBRARY_PATH"] = b
    lf = "%s/srv_%s_%d.log" % (O, arm, r); p = subprocess.Popen([srv, "-m", m, "--model-draft", d] + LINE + ["--host", "127.0.0.1", "--port", str(PORT)], stdout=open(lf, "w"), stderr=subprocess.STDOUT, env=e, cwd=b); z = {"arm": arm, "round": r}
    try:
        for _ in range(1200):
            if p.poll() is not None: raise RuntimeError("server ended while loading: " + open(lf, errors="replace").read()[-500:])
            try:
                if json.load(urllib.request.urlopen("http://127.0.0.1:%d/health" % PORT, timeout=3)).get("status") == "ok": break
            except Exception: time.sleep(0.5)  # noqa: BLE001
        ask(notes(300, 900 + r), 24, {}); z["alone"] = ask(notes(560, r), 24, {}); z["q"] = ask(QS[2 * r % 6], 64, {}); z["a16"], z["b16"] = pair(notes(560, r + 20), QS[(2 * r + 1) % 6]); z["a48"], z["b48"] = pair(notes(1680, r + 40), QS[(2 * r + 3) % 6]); z["alive"] = p.poll() is None; er = [k for k, v in z.items() if isinstance(v, dict) and v.get("err")]
        if er or not z["alive"]: z["err"] = str({k: z[k]["err"] for k in er})[:400]
    except Exception as x: z["err"] = repr(x)[:500]; log(traceback.format_exc()[-500:])  # noqa: BLE001
    p.terminate()
    try: p.wait(60)
    except subprocess.TimeoutExpired: p.kill(); p.wait()
    time.sleep(2); t = open(lf, errors="replace").read(); z["line"] = "LLAMA_SERVER_PROMPT_SHARE = 25" in t; z["steps"] = re.findall(r"LLAMA_SERVER_PROMPT_SHARE: (\d+) steps for short prompts", t)[-3:]; z["gpu"] = {"cuda": "CUDA0", "rocm": "ROCm0", "vulkan": "Vulkan0"}[GPU] in t; rows.append(z); json.dump(rows, open(O + "/rows.json", "w"), indent=1)
    log(arm, r, z.get("err") or {k: round(v["first"], 2) for k, v in z.items() if isinstance(v, dict)}, "tokens", [(z.get(k) or {}).get("n") for k in ("alone", "a16", "a48")], "line", z["line"], "steps", z["steps"])


def main():
    srv, m, d = files(); log("files ready", srv); A = list(ARMS)
    for r in range(a.rounds):
        for arm in (A if r % 2 == 0 else A[::-1]):
            if time.time() - T0 > a.max_min * 60: log("time is up"); break
            start(srv, m, d, arm, r)
    g = {(z["arm"], z["round"]): z for z in rows if not z.get("err")}; R = [r for r in range(a.rounds) if all((x, r) in g for x in ARMS)]; bad = []; L = ["%s, %s, %d complete rounds. First token in s, median; on = LLAMA_SERVER_PROMPT_SHARE=25" % (a.tag, a.kind, len(R)), "", "| | off | on | on / off | off again / off |", "|---|---|---|---|---|"]
    len(R) < 3 and void.append("%d complete rounds" % len(R)); any(z["line"] != (z["arm"] == "on") for z in rows) and void.append("line of the switch"); all(z["gpu"] for z in rows) or void.append("no graphics card"); bad += ["%s %d: %s" % (z["arm"], z["round"], z["err"][:200]) for z in rows if z.get("err")]
    if R:
        F = {}
        for k, n in (("alone", "16K prompt alone"), ("a16", "16K prompt, question behind it"), ("b16", "the question behind 16K"), ("a48", "48K prompt, question behind it"), ("b48", "the question behind 48K")):
            v = {x: [g[x, r][k]["first"] for r in R] for x in ARMS}; q = {x: st.median(i / j for i, j in zip(v[x], v["off"])) for x in ARMS}; F[k] = q; L.append("| %s | %.2f | %.2f | %.3f | %.3f |" % (n, st.median(v["off"]), st.median(v["on"]), q["on"], q["off2"]))
        F["b48"]["on"] > 0.5 and bad.append("WAIT"); nz = lambda k: abs(F[k]["off2"] - 1)
        bad += ["LOSS " + k for k in ("a16", "a48") if F[k]["on"] - 1 > max(0.05, nz(k) + 0.01)]; F["alone"]["on"] - 1 > 0.01 + nz("alone") and bad.append("ALONE speed")
        bad += ["ALONE text round %d %s" % (r, k) for r in R for k in ("alone", "q") if len({g[x, r][k]["text"] for x in ARMS}) > 1]
        L.append("\nsame reply beside another chat: %s" % {k: "%d of %d (off again %d)" % (sum(g["on", r][k]["text"] == g["off", r][k]["text"] for r in R), len(R), sum(g["off2", r][k]["text"] == g["off", r][k]["text"] for r in R)) for k in ("a16", "b16", "a48", "b48")})
    v = "VOID" if void else "FAIL" if bad else "PASS"; L.append("\nVERDICT %s %s" % (v, "; ".join(void + bad))); s = "\n".join(L); print(s, flush=True); open(O + "/SUMMARY.md", "w", encoding="utf-8").write(s + "\n"); sys.exit(v != "PASS")


if __name__ == "__main__": main()
