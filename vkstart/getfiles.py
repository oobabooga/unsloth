#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""getfiles.py WORK : downloads the public models and the two public llama.cpp packages of the speed gate into WORK/m, checks every sha256, unpacks the packages into WORK/bins and lets each DLL load once.
It can be started again at any time: what is complete stays. Only the Python standard library. Changes nothing outside WORK. Last line: SETUP OK or SETUP NOT COMPLETE."""
import concurrent.futures as cf, ctypes, glob, hashlib, json, os, subprocess, sys, time, urllib.request, zipfile
HF = "https://huggingface.co/unsloth/"; REL = "https://github.com/unslothai/llama.cpp/releases/download/b13656-mix-852f67f/"
G, I, Q = "gemma-4-26B-A4B-it-GGUF/resolve/c099eb48e663fd284577b04978a94ffccb261841/", "Inkling-2-Mini-GGUF/resolve/8078d149286eec7193795413b9e0643da6d11fa1/", "Qwen3.8-27B-GGUF/resolve/4af51b3542f775b0a8e4b310bfb3f17e01c306c9/"
F = [(REL + "app-b13656-mix-852f67f-windows-x64-rocm-gfx1151.zip", "6665ef2c01f7d5451442e47b0c101c62549e03e67d04740d2dbac73c43c6da93"), (REL + "app-b13656-mix-852f67f-windows-x64-vulkan.zip", "077e8e7eea697117051bfabb2853884b7081079075c3dc89b166bf33898a3c2f"),
     (HF + G + "gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf", "ef728c8e0c337fd1067b947af006e38a9ef2419e56feced4fd29b4bf0636e30c"), (HF + G + "mtp-gemma-4-26B-A4B-it.gguf", "6326fb9f5e487aa8dcdd313a091e3c67724cb2a666ec3b7d2895b5b26d93ed1b"),
     (HF + I + "Inkling-2-Mini-UD-Q4_K_XL.gguf", "e64276656f072e9b2197a61723667cbdb71da66a716ffd966e572c21088f3cd3"), (HF + I + "dspark-Inkling-2-Mini-Q8_0.gguf", "3da00cf7c31bbe5662b3c0d373ecf782d74d32ef43990acc158ce60c2add72e0"),
     (HF + Q + "Qwen3.8-27B-UD-Q4_K_XL.gguf", "2a5f3565f39cf885103da591182c1266da64745737b42b452fd3e675369f1211"),
     (HF + "Qwen3.5-9B-GGUF/resolve/3885219b6810b007914f3a7950a8d1b469d598a5/" + "Qwen3.5-9B-UD-Q4_K_XL.gguf", "6f5d30666c2d8ae16a306e616d95341dcf3cc46810df84d7e6f5a7d1e4c1b293")]
X = HF + "Muse-Glimmer-1.5-30B-GGUF/resolve/29b3d2c34632b7d5f2df1a915c00cba1657d00b2/"
if "--muse" in sys.argv: F += [(X + "Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf", "638bff03d01a73b9a6efb869f8044e629f42664e947d1fc41956cdc192d584fa"), (X + "dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf", "06617fd223cfaaa9ced6eb06d926a63e28b91f3ddfe9601de39933203f0e4be9")]
PART = 64 << 20


def req(u, a=None, b=None): return urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "python", **({"Range": "bytes=%d-%d" % (a, b)} if a is not None else {})}), timeout=120)


def get(u, sha, d):
    n = os.path.join(d, u.rsplit("/", 1)[1]); ok = n + ".ok"
    if os.path.exists(ok): return "have " + os.path.basename(n)
    with req(u, 0, 0) as r: size = int(r.headers["Content-Range"].split("/")[1]); real = r.geturl()
    done = set(json.load(open(n + ".parts"))) if os.path.exists(n + ".parts") and os.path.exists(n) else set(); t = time.time()
    if not os.path.exists(n): open(n, "wb").close()
    def part(i):
        a = i * PART; b = min(size, a + PART) - 1
        for k in range(8):
            try:
                with req(u, a, b) as r: x = r.read()
                assert len(x) == b - a + 1
                with open(n, "r+b") as f: f.seek(a); f.write(x)
                return i
            except Exception as e:
                if k == 7: raise
                time.sleep(3 * (k + 1))
    with cf.ThreadPoolExecutor(6) as e:
        for i in e.map(part, [i for i in range((size + PART - 1) // PART) if i not in done]): done.add(i); json.dump(sorted(done), open(n + ".parts", "w"))
    h = hashlib.sha256()
    with open(n, "rb") as f:
        for x in iter(lambda: f.read(1 << 24), b""): h.update(x)
    if h.hexdigest() != sha or os.path.getsize(n) != size: os.remove(n); os.remove(n + ".parts"); raise RuntimeError("wrong sha256: " + n)
    os.remove(n + ".parts"); open(ok, "w").write(sha); return "%s %.2f GB in %.0f s, sha256 right" % (os.path.basename(n), size / 1e9, time.time() - t)


def inner(d):
    ctypes.windll.kernel32.SetErrorMode(1); os.environ["PATH"] = d + os.pathsep + os.environ["PATH"]; os.add_dll_directory(d); o = {"dll": {}}
    for _ in range(2):
        t = time.time()
        try: r = subprocess.run([os.path.join(d, "llama-server.exe"), "--version"], capture_output=True, text=True, errors="replace", timeout=180); o.setdefault("start", []).append([r.returncode, round(time.time() - t, 2), (r.stdout + r.stderr).strip()[:200]])
        except OSError as x: o.setdefault("start", []).append([x.winerror, round(time.time() - t, 2), str(x)[:200]])
    for f in sorted(glob.glob(os.path.join(d, "*.dll"))):
        try: ctypes.WinDLL(f); o["dll"][os.path.basename(f)] = ""
        except OSError as x: o["dll"][os.path.basename(f)] = "%s %s" % (x.winerror, str(x)[:160])
    print("JSON" + json.dumps(o))


def check(name, d):
    """refused files are asked up to 3 times (one refusal can be a slow answer of the cloud)"""
    d = next(os.path.dirname(x) for x in glob.glob(d + "/**/llama-server.exe", recursive=True)); bad = {}
    for k in range(3):
        r = subprocess.run([sys.executable, "-X", "utf8", os.path.abspath(__file__), "--inner", d], capture_output=True, text=True, errors="replace", timeout=900); j = next((json.loads(x[4:]) for x in r.stdout.splitlines() if x.startswith("JSON")), None)
        if not j: bad = {"check": (r.stderr or r.stdout)[-400:]}; time.sleep(20); continue
        bad = {x: y for x, y in j["dll"].items() if y}
        if j["start"][0][0]: bad["llama-server.exe"] = str(j["start"][0])
        print(name, "start", j["start"], "| %d of %d DLLs loaded" % (sum(not y for y in j["dll"].values()), len(j["dll"])), bad or "", flush=True)
        if not bad: break
        time.sleep(20)
    if not bad: r = subprocess.run([d + "/llama-server.exe", "--list-devices"], capture_output=True, text=True, errors="replace", timeout=180, env=dict(os.environ, PATH=d + os.pathsep + os.environ["PATH"])); print((r.stdout + r.stderr)[-900:], flush=True)
    return bad


def main():
    W = os.path.abspath(sys.argv[1]); m = os.path.join(W, "m"); [os.makedirs(os.path.join(W, x), exist_ok=True) for x in ("m", "bins")]; bad = []
    with cf.ThreadPoolExecutor(3) as e:
        for f, x in [(e.submit(get, u, s, m), u) for u, s in F]:
            try: print(f.result(), flush=True)
            except Exception as y: bad.append(x); print("FAILED", x, repr(y)[:300], flush=True)
    for a, u in (("rocm_x", F[0][0]), ("vulkan_x", F[1][0])):
        z = os.path.join(m, u.rsplit("/", 1)[1]); d = os.path.join(W, "bins", a)
        if not os.path.exists(z + ".ok"): continue
        if not glob.glob(d + "/**/llama-server.exe", recursive=True): zipfile.ZipFile(z).extractall(d)
        b = check(a, d); b and bad.append("%s %s" % (a, b))
    print("SETUP NOT COMPLETE: %s" % bad if bad else "SETUP OK", flush=True); sys.exit(bool(bad))


if __name__ == "__main__": inner(sys.argv[2]) if sys.argv[1] == "--inner" else main()
