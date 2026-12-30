# SPDX-License-Identifier: AGPL-3.0-only
"""get.py WORK: public models at pinned revisions and the published Windows package, sha256 checked, no token. Standard library only."""
import concurrent.futures as cf, hashlib, os, sys, time, urllib.request, zipfile
W = os.path.abspath(sys.argv[1]); T = "b13729-mix-e7aa4c8"; Z = "app-%s-windows-x64-rocm-gfx1151.zip" % T; H = "https://huggingface.co/unsloth/"
G = H + "gemma-4-26B-A4B-it-GGUF/resolve/c099eb48e663fd284577b04978a94ffccb261841/"; Q = H + "Qwen3.5-9B-GGUF/resolve/3885219b6810b007914f3a7950a8d1b469d598a5/"
J = [("https://github.com/unslothai/llama.cpp/releases/download/%s/%s" % (T, Z), "dl/" + Z, "11be5501b8264ade2ca9823ca33c9f52ab3ae13629a7bf247ac3a77bc705706a"),
     (G + "gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf", "m/g26/gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf", "ef728c8e0c337fd1067b947af006e38a9ef2419e56feced4fd29b4bf0636e30c"), (G + "mmproj-BF16.gguf", "m/g26/mmproj-BF16.gguf", "41926ed5f1403cf5add23b0684992805ea6f97253096132e769e65646b8cef9d"),
     (G + "mtp-gemma-4-26B-A4B-it.gguf", "m/g26/mtp-gemma-4-26B-A4B-it.gguf", "6326fb9f5e487aa8dcdd313a091e3c67724cb2a666ec3b7d2895b5b26d93ed1b"), (Q + "Qwen3.5-9B-UD-Q4_K_XL.gguf", "m/q59/Qwen3.5-9B-UD-Q4_K_XL.gguf", "6f5d30666c2d8ae16a306e616d95341dcf3cc46810df84d7e6f5a7d1e4c1b293"),
     (Q + "mmproj-BF16.gguf", "m/q59/mmproj-BF16.gguf", "853698ce7aa6c7ba732478bad280240969ddf7b0fcbf93900046f63903a83383")]
def get(j):
    u, d, want = j; d = os.path.join(W, *d.split("/")); os.makedirs(os.path.dirname(d), exist_ok=True); t = time.time()
    for n in range(8):
        try:
            have = os.path.getsize(d) if os.path.exists(d) else 0; r = urllib.request.urlopen(urllib.request.Request(u, headers={"Range": "bytes=%d-" % have} if have else {}), timeout=60)
            with open(d, "ab" if have and r.status == 206 else "wb") as f:
                while b := r.read(1 << 22): f.write(b)
        except Exception as x:
            print("again", os.path.basename(d), repr(x)[:120], flush=True)
            if "416" not in repr(x): time.sleep(5); continue
        h = hashlib.sha256()
        with open(d, "rb") as f:
            while b := f.read(1 << 24): h.update(b)
        if h.hexdigest() == want: return "ok %s %.0f s" % (os.path.basename(d), time.time() - t)
        if os.path.getsize(d) and n: os.remove(d)
    raise SystemExit("FAILED " + u)
with cf.ThreadPoolExecutor(4) as ex:
    for x in ex.map(get, J): print(x, flush=True)
zipfile.ZipFile(os.path.join(W, "dl", Z)).extractall(os.path.join(W, "pk")); r = [d for d, _, f in os.walk(os.path.join(W, "pk")) if "llama-server.exe" in f]; open(os.path.join(W, "pkdir.txt"), "w").write(r[0]); print("GET ok", r)
