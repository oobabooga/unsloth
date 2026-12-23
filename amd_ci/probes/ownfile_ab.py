"""A model searched the web for a file it wrote itself. Does it read or edit the file next?  Raw llama-server on recorded prompts; arms differ only in how the search result ends."""
import argparse, concurrent.futures as cf, json, os, re, subprocess, sys, time, urllib.request
ap = argparse.ArgumentParser()
for k in ("server", "repo", "file", "out", "tools", "samples"): ap.add_argument("--" + k, required=True)
ap.add_argument("--seeds", type=int, default=2); ap.add_argument("--slots", type=int, default=6); ap.add_argument("--port", type=int, default=18193); ap.add_argument("--limit-min", type=float, default=90)
a = ap.parse_args(); T0 = time.time()
ENDS = {"now": lambda f: "", "either": lambda f: f"\n\n{f} is a file in your working folder, and this search did not read it. To read it, use terminal or python.",
        "call": lambda f: f"\n\n{f} is a file in your working folder, and this search did not read it. To read it, call terminal with {{\"command\": \"cat {f}\"}}."}
S = json.load(open(a.samples)); T = json.load(open(a.tools)); tools, tips = T["tools"], T["system"]
from huggingface_hub import hf_hub_download
os.makedirs(a.out, exist_ok=True); model = hf_hub_download(a.repo, a.file)
srv = subprocess.Popen([a.server, "-m", model, "--port", str(a.port), "--host", "127.0.0.1", "-np", str(a.slots), "-c", str(a.slots * 12288), "-ngl", "99", "--jinja", "--no-webui", "--no-warmup"], stdout=open(f"{a.out}/server.log", "w"), stderr=subprocess.STDOUT)
def post(path, body): return json.loads(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{a.port}{path}", json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=1800).read())
def kind(calls, f):
    for n, x in calls:
        w = re.search(r"open\([^)]*['\"][wa]b?['\"]|cat\s*>|<<|write_text", x)
        if n == "edit_file": return "edits it" if f in x else "other"
        if n in ("terminal", "python"): return ("writes it" if w else "reads it") if f in x else "other"
        if n == "web_search": return "searches again"
    return "other"
try:
    for _ in range(600):
        if srv.poll() is not None: sys.exit("server died\n" + open(f"{a.out}/server.log").read()[-3000:])
        try: urllib.request.urlopen(f"http://127.0.0.1:{a.port}/health", timeout=3); break
        except Exception: time.sleep(2)
    def run(job):
        seed, i, arm = job; s = S[i]
        if time.time() - T0 > a.limit_min * 60: return None
        m = [{"role": "system", "content": tips}, {"role": "user", "content": s["prompt"]}] + json.loads(json.dumps(s["messages"])); m[-1]["content"] += ENDS[arm](s["file"])
        try: d = post("/v1/chat/completions", {"messages": m, "tools": tools, "temperature": 0.6, "top_p": 0.95, "top_k": 20, "seed": 3407 + seed, "max_tokens": 1500, "chat_template_kwargs": {"enable_thinking": True}})
        except Exception as e: return dict(name="own file", case=i, arm=arm, seed=seed, think=1, kind="error", ok=False, err=str(e)[:200])
        g = d["choices"][0]; calls = [(c["function"]["name"], c["function"]["arguments"] or "") for c in g["message"].get("tool_calls") or []]; k = kind(calls, s["file"])
        if not calls and g["finish_reason"] == "length": k = "long call or thought"
        return dict(name="own file", case=i, run=s["run"], arm=arm, seed=seed, think=1, kind=k, ok=k in ("reads it", "edits it"), err=None, calls=[(n, x[:200]) for n, x in calls], fin=g["finish_reason"])
    jobs = [(s, i, arm) for s in range(a.seeds) for i in range(len(S)) for arm in ENDS]; rows = []
    with cf.ThreadPoolExecutor(a.slots) as ex, open(f"{a.out}/rows.jsonl", "w") as f:
        for r in ex.map(run, jobs):
            if r: rows.append(r); f.write(json.dumps(r, ensure_ascii=False) + "\n"); f.flush()
finally: srv.terminate()
from collections import Counter
print(f"{len(rows)} of {len(jobs)} replies in {time.time()-T0:.0f}s, errors {sum(bool(r['err']) for r in rows)}")
for arm in ENDS: print(f"  {arm:8}", dict(Counter(r["kind"] for r in rows if r["arm"] == arm).most_common()))
