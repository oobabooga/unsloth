"""gen_graph.py for several models, one child each, then hip_graph.py; one compact line per model and row count. argv: names of M, "hip" for hip_graph.py. Output: $TESTQ_OUT"""
import json, os, subprocess, sys
h = os.path.dirname(os.path.abspath(__file__)); O = os.environ.get("TESTQ_OUT", "."); os.makedirs(O, exist_ok = True); bad = 0
M = {"e2b-gguf": ("gguf", "unsloth/gemma-4-E2B-it-GGUF", "gemma-4-E2B-it-UD-Q4_K_XL.gguf"), "e2b-4bit": ("4bit", "unsloth/gemma-4-E2B-it"), "e2b-16bit": ("16bit", "unsloth/gemma-4-E2B-it"),
     "q35-gguf": ("gguf", "unsloth/Qwen3.5-2B-GGUF", "Qwen3.5-2B-UD-Q4_K_XL.gguf"), "q35-4bit": ("4bit", "unsloth/Qwen3.5-2B"), "q35-16bit": ("16bit", "unsloth/Qwen3.5-2B"),
     "oss-4bit": ("4bit", "unsloth/gpt-oss-20b-unsloth-bnb-4bit"), "oss-gguf": ("gguf", "unsloth/gpt-oss-20b-GGUF", "gpt-oss-20b-UD-Q4_K_XL.gguf"), "g26-gguf": ("gguf", "unsloth/gemma-4-26B-A4B-it-GGUF", "gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf")}
N = sys.argv[1:] if os.environ.get("TESTQ_STATE") != "base" else sys.argv[1:2]   # base: main decodes eagerly, one name shows it
for n in N:
    f = os.path.join(O, f"{n}.json"); cmd = [sys.executable, "-u", h + "/hip_graph.py", f] if n == "hip" else [sys.executable, "-u", h + "/gen_graph.py", f, *M[n]]
    with open(os.path.join(O, n + ".log"), "w", encoding = "utf-8", errors = "replace") as log: rc = subprocess.run(cmd, stdout = log, stderr = subprocess.STDOUT, env = {**os.environ, "PYTHONUTF8": "1"}).returncode
    bad |= rc != 0; print("GEN", n, "rc", rc, flush = True)
    try: d = json.load(open(f))
    except Exception as e: d = {}; print("GEN", n, "no result", repr(e)[:100], open(os.path.join(O, n + ".log"), encoding = "utf-8", errors = "replace").read()[-1500:], flush = True)
    for k, c in d.get("cases", {}).items(): print("GEN hip", k, c, flush = True)
    for a in d.get("arms", ()): g = a.get("graphs") or {}; print("GEN", n, a["rows"], "rows", a["arm"], a.get("ms per token"), "ms/token, first call", a.get("first call s"), "s, peak", a.get("peak GB"), "GB, same bits", a.get("same bits"), "tokens", a.get("same tokens"), "captures", g.get("captures"), "replays", g.get("replays"), "refusals", g.get("refusals"), (g.get("refused") or [])[:2], (g.get("capture_errors") or [])[:1], a.get("plans"), a.get("error", "")[-300:], flush = True)
sys.exit(int(bad))
