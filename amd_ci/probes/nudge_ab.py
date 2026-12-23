"""A command failed. What does the model do next, with and without the line that asks for another approach?  Raw llama-server on recorded prompts; arms differ only in how the search result ends."""
import argparse, concurrent.futures as cf, json, os, re, subprocess, sys, time, urllib.request
ap = argparse.ArgumentParser()
for k in ("server", "repo", "file", "out", "tools", "samples"): ap.add_argument("--" + k, required=True)
ap.add_argument("--seeds", type=int, default=2); ap.add_argument("--slots", type=int, default=6); ap.add_argument("--port", type=int, default=18193); ap.add_argument("--limit-min", type=float, default=90)
a = ap.parse_args(); T0 = time.time()
N = "\n\nThe tool call encountered an issue. Please try a different approach or rephrase your request."
ENDS = {"now": lambda c: c, "without": lambda c: c.replace(N, "") if "Exit code" in c[:200] else c}
S = json.load(open(a.samples)); T = json.load(open(a.tools)); tools, tips = T["tools"], T["system"]
from huggingface_hub import hf_hub_download
os.makedirs(a.out, exist_ok=True); model = hf_hub_download(a.repo, a.file)
shards = re.search(r"-00001-of-(\d+)\.gguf$", a.file)
for k in range(2, int(shards[1]) + 1) if shards else (): hf_hub_download(a.repo, a.file.replace("-00001-of-", f"-{k:05d}-of-"))
srv = subprocess.Popen([a.server, "-m", model, "--port", str(a.port), "--host", "127.0.0.1", "-np", str(a.slots), "-c", str(a.slots * 12288), "-ngl", "99", "--jinja", "--no-webui", "--no-warmup"], stdout=open(f"{a.out}/server.log", "w"), stderr=subprocess.STDOUT)
def post(path, body): return json.loads(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{a.port}{path}", json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=1800).read())
def kind(calls, f):
    for n, x in calls:
        if n == "web_search": return "searches the web"
        try: d = json.loads(x)
        except Exception: d = {}
        if n == "edit_file":
            e = d.get("edits") or [d]; return "whole file again" if any(isinstance(y, dict) and not str(y.get("old_string") or "") for y in e) or len(x) > 6000 else "edits"
        if n in ("terminal", "python"):
            w = re.search(r"open\([^)]*['\"][wa]b?['\"]|cat\s*>|<<|write_text", x); defs = len(re.findall(r"\bdef \w+", x))
            return "whole file again" if w and defs >= 4 else "edits" if w or "sed -i" in x or ".replace(" in x else "reads or runs"
    return "other"
try:
    for _ in range(600):
        if srv.poll() is not None: sys.exit("server died\n" + open(f"{a.out}/server.log").read()[-3000:])
        try: urllib.request.urlopen(f"http://127.0.0.1:{a.port}/health", timeout=3); break
        except Exception: time.sleep(2)
    def run(job):
        seed, i, arm = job; s = S[i]
        if time.time() - T0 > a.limit_min * 60: return None
        m = [{"role": "system", "content": tips}, {"role": "user", "content": s["prompt"]}] + json.loads(json.dumps(s["messages"])); 
        for x in m:
            if x["role"] == "tool": x["content"] = ENDS[arm](x["content"])
        try: d = post("/v1/chat/completions", {"messages": m, "tools": tools, "temperature": 0.6, "top_p": 0.95, "top_k": 20, "seed": 3407 + seed, "max_tokens": 2600, "chat_template_kwargs": {"enable_thinking": True}})
        except Exception as e: return dict(name="failed command", case=i, arm=arm, seed=seed, think=1, kind="error", ok=False, err=str(e)[:200])
        g = d["choices"][0]; calls = [(c["function"]["name"], c["function"]["arguments"] or "") for c in g["message"].get("tool_calls") or []]; k = kind(calls, s["file"])
        if g["finish_reason"] == "length" and k == "other": k = "whole file again" if len(re.findall(r"\bdef \w+", str(g["message"]))) >= 4 else k
        if not calls and g["finish_reason"] == "length" and k == "other": k = "long call or thought"
        return dict(name="failed command", case=i, run=s["run"], arm=arm, seed=seed, think=1, kind=k, ok=k in ("edits", "reads or runs"), err=None, calls=[(n, x[:200]) for n, x in calls], fin=g["finish_reason"])
    jobs = [(s, i, arm) for s in range(a.seeds) for i in range(len(S)) for arm in ENDS]; rows = []
    with cf.ThreadPoolExecutor(a.slots) as ex, open(f"{a.out}/rows.jsonl", "w") as f:
        for r in ex.map(run, jobs):
            if r: rows.append(r); f.write(json.dumps(r, ensure_ascii=False) + "\n"); f.flush()
finally: srv.terminate()
from collections import Counter
print(f"{len(rows)} of {len(jobs)} replies in {time.time()-T0:.0f}s, errors {sum(bool(r['err']) for r in rows)}")
for arm in ENDS: print(f"  {arm:8}", dict(Counter(r["kind"] for r in rows if r["arm"] == arm).most_common()))
