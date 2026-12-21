"""Greedy llama-server decode per arm, md5 + first token differing from BASE.
usage: greedy.py <W> <LOGS> <MODEL>"""
import hashlib, json, os, subprocess, sys, time, urllib.request

W, LOGS, MODEL = sys.argv[1:4]
PORT = 18268
src = open(f"{W}/base/src/llama-context.cpp", encoding="utf-8").read()[:8000]
PROMPT = src + "\n\nExplain the code above function by function."
COMMON = ["-m", MODEL, "--cpu-moe", "-fa", "on", "-c", "8192", "-np", "1", "--temp", "0", "--seed", "1",
          "-ngl", "99", "--no-webui", "--port", str(PORT), "-lv", "4"]
OT = ["-ot", r"blk\.(0|1|2|3)\.ffn_.*_exps\.=ROCm0"]
ARMS = [
    ("base", "base", []),
    ("head-cache", "head", ["--moe-cache-mib", "8000"]),
    ("mirror-cache", "mirror", ["--moe-cache-mib", "8000"]),
    ("base-4gpu", "base", OT),
]


def post(path, body, timeout=1800):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def run(name, build, extra):
    log = open(f"{LOGS}/server-{name}.log", "w")
    # -ot must precede --cpu-moe (first matching override wins)
    pre, post_ = (extra, []) if extra == OT else ([], extra)
    args = [f"{W}/{build}/build/bin/llama-server"] + pre + COMMON + post_
    p = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT)
    try:
        for _ in range(360):
            if p.poll() is not None:
                return {"error": f"server exited rc={p.returncode}"}
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=5)
                break
            except Exception:
                time.sleep(5)
        r = post("/completion", {"prompt": PROMPT, "n_predict": 128, "temperature": 0, "seed": 1,
                                 "cache_prompt": False, "return_tokens": True, "ignore_eos": False})
        toks = r.get("tokens") or []
        return {"content": r["content"], "tokens": toks, "n_prompt": r.get("timings", {}).get("prompt_n"),
                "tps": r.get("timings", {}).get("predicted_per_second"),
                "md5": hashlib.md5(r["content"].encode()).hexdigest()}
    finally:
        p.terminate()
        try:
            p.wait(60)
        except subprocess.TimeoutExpired:
            p.kill()
        log.close()
        time.sleep(3)


res = {}
for name, build, extra in ARMS:
    res[name] = run(name, build, extra)
    print(name, {k: v for k, v in res[name].items() if k not in ("content", "tokens")}, flush=True)
    os.system(f"grep -E 'MoE cache lookups|look up and fill the cache' {LOGS}/server-{name}.log | head -4")

b = res["base"].get("tokens", [])
for name, r in res.items():
    t = r.get("tokens", [])
    first = next((i for i in range(min(len(b), len(t))) if b[i] != t[i]), None)
    if first is None and len(b) != len(t):
        first = min(len(b), len(t))
    r["first_diff_vs_base"] = first
json.dump(res, open(f"{LOGS}/greedy.json", "w"), indent=1)
print("| arm | md5 | tokens | first token differing from BASE (0-based) | tok/s |")
print("|---|---|---|---|---|")
for name, r in res.items():
    print(f"| {name} | {r.get('md5', r.get('error'))} | {len(r.get('tokens', []))} | "
          f"{'same' if r['first_diff_vs_base'] is None else r['first_diff_vs_base']} | {r.get('tps')} |")
