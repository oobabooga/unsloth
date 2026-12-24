"""get.py DIR TAG : published Linux Vulkan package and public GGUFs, sha256 checked, no token"""
import concurrent.futures as cf, hashlib, json, os, sys, time, urllib.request
D, T = sys.argv[1:3]; UA = {"User-Agent": "bench-fetch/1.0"}; os.makedirs(D, exist_ok=True); o = lambda u: urllib.request.urlopen(urllib.request.Request(u, headers=UA), timeout=300)
R = "https://github.com/unslothai/llama.cpp/releases/download/%s/" % T; n = "app-%s-linux-x64-vulkan.tar.gz" % T; L = [(R + n, "vk.tar.gz", json.load(o(R + "llama-prebuilt-sha256.json"))["artifacts"][n]["sha256"])]
FILES = [("unsloth/Qwen4-35B-A3B-GGUF", "3260a77d6f04ad2a5b227b1915b6a1d148140fad", "UD-Q4_K_XL/"), ("unsloth/gemma-4-26B-A4B-it-GGUF", "c099eb48e663fd284577b04978a94ffccb261841", "gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf"), ("unsloth/gemma-4-26B-A4B-it-GGUF", "c099eb48e663fd284577b04978a94ffccb261841", "mtp-gemma-4-26B-A4B-it.gguf")]
for repo, rev, sub in FILES:
    for x in json.load(o("https://huggingface.co/api/models/%s/tree/%s%s" % (repo, rev, "/" + os.path.dirname(sub) if "/" in sub else ""))):
        if x["path"].startswith(sub): L.append(("https://huggingface.co/%s/resolve/%s/%s" % (repo, rev, x["path"]), os.path.basename(x["path"]), x["lfs"]["oid"]))
def get(q):
    for i in range(5):
        try:
            h = hashlib.sha256(); r = o(q[0]); f = open(os.path.join(D, q[1]), "wb"); [(f.write(b), h.update(b)) for b in iter(lambda: r.read(1 << 22), b"")]; f.close()
            if h.hexdigest() == q[2]: print("ok", q[1], flush=True); return 1
            print("sha differs", q[1], flush=True)
        except Exception as e: print("retry", q[1], repr(e)[:150], flush=True)  # noqa: BLE001
        time.sleep(10 * i + 5)
    return 0
with cf.ThreadPoolExecutor(3) as ex: ok = list(ex.map(get, L))
print(len(L), "files"); sys.exit(not (all(ok) and len(L) == 5))
