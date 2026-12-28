#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""ci_srv.py WORK VK KIT : whole requests of NemoChonk with the picture of ggml-org/llama.cpp#35825, public Vulkan package: as shipped and with --no-mmproj-offload"""
import base64, glob, json, os, re, subprocess as sp, sys, time, urllib.error, urllib.request
W, VK, K = (os.path.abspath(x) for x in sys.argv[1:4]); OUT, M = W + "/out", W + "/m"; os.makedirs(OUT, exist_ok=True); os.makedirs(M, exist_ok=True); s = glob.glob(VK + "/**/llama-server", recursive=True)[0]; d = os.path.dirname(s); PORT = 18451
def get(url, n):
    p = M + "/" + n; r = sp.run(["curl", "-sSfL", "--retry", "5", "-C", "-", "-o", p, url]).returncode; print("got", n, os.path.getsize(p), "rc", r, flush=True); return p
R = "https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF/resolve/230bd63684ec5070de38c6feecec8ce2767de429/"
f16, mod = get(R + "mmproj-F16.gguf", "f16.gguf"), get(R + "NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf", "n.gguf")
PIC = {"frame": get("https://gist.githubusercontent.com/farezv/db27b75accde100e6af757b779df3845/raw/7df4a48f9dac066381719fc27f64454fe86d9d0d/frame.png", "frame.png"), "news": K + "/kit/img/news_1540x1036.png"}
def post(p, b=None, t=900): return json.loads(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:%d%s" % (PORT, p), json.dumps(b).encode() if b else None, {"Content-Type": "application/json"}), timeout=t).read())
def ask(name, content, n=160):
    t = time.time()
    try: j = post("/v1/chat/completions", {"messages": [{"role": "user", "content": content}], "max_tokens": n, "temperature": 0}); m = j["choices"][0]["message"]; r = "ok | " + ((m.get("reasoning_content") or "") + " | " + (m.get("content") or ""))[:600].replace("\n", " ")
    except urllib.error.HTTPError as e: r = "FAILED %d | " % e.code + e.read().decode(errors="replace")[:220]
    except Exception as e: r = "FAILED | " + repr(e)[:200]
    print("ROW %-8s %5.1f s %s" % (name, time.time() - t, r), flush=True)
pic = lambda n: [{"type": "text", "text": "What is in this picture?"}, {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(open(PIC[n], "rb").read()).decode()}}]
long = "".join("The committee discussed water, rail and power projects in detail, and each member named one risk of project number %d. " % k for k in range(100)) + "Summarise this."
for name, extra in (("shipped", []), ("shipped, model loaded again", []), ("--no-mmproj-offload", ["--no-mmproj-offload"])):
    print("== " + name, flush=True); e = {k: v for k, v in os.environ.items() if not re.search("TOKEN|SECRET|GGML_|LLAMA_", k)}; e["LD_LIBRARY_PATH"] = d; log = OUT + "/srv_%s.log" % re.sub("[^a-z]+", "_", name); p = sp.Popen([s, "-m", mod, "--mmproj", f16, "--host", "127.0.0.1", "--port", str(PORT), "-c", "32768", "--parallel", "2", "--kv-unified", "-ngl", "-1", "--fit", "off", "--flash-attn", "on", "--jinja", "--verbosity", "4", *extra], stdout=open(log, "w"), stderr=sp.STDOUT, env=e); t = time.time()
    while True:
        assert p.poll() is None and time.time() - t < 900, "server not ready"
        try:
            if post("/health", t=3).get("status") == "ok": break
        except Exception: time.sleep(1)
    if "again" in name: ask("text", long); ask("text", long + " Again."); ask("short", "Name 3 rivers."); ask("news", pic("news")); p.terminate(); p.wait(); time.sleep(3); continue
    ask("text", long); ask("news", pic("news")); ask("text", long + " Again."); ask("frame", pic("frame"))
    for k in range(3): ask("text%d" % k, long + " Number %d." % k); ask("short%d" % k, "Name %d rivers." % (k + 3))
    ask("frame", pic("frame")); ask("news", pic("news")); p.terminate(); p.wait(); print("non-finite lines in the log:", sum("non-finite" in l for l in open(log, errors="replace"))); time.sleep(3)
print("=== DONE")
