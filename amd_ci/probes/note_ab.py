"""The second request after a last answer that was only a tool call: which wording of its note keeps the model from saying that a call which never ran gave no output?  Raw llama-server, no tools in the request, the page's sampling."""
import argparse, concurrent.futures as cf, json, os, re, subprocess, sys, time, urllib.request
ap = argparse.ArgumentParser(); ap.add_argument("--server", required=True); ap.add_argument("--models", required=True); ap.add_argument("--out", required=True); ap.add_argument("--seeds", type=int, default=8); ap.add_argument("--arms", default="")
a = ap.parse_args(); T0 = time.time()
USED = "You have used all available tool calls. Based on everything you have found so far, provide your final answer now. Do not call any more tools."
END = " Write your answer now from the results above, in plain text."
ARMS = {"now": "Tools are no longer available." + END,
        "last": "Tools are no longer available, so your last call was not run." + END,
        "after": "Tools are no longer available, so the call you wrote after these results was not run." + END,
        "nothing": "Tools are no longer available, and nothing was run after the results above." + END,
        "noresult": "Tools are no longer available, so a step without a result above was not run." + END}
def t(cmd): return ("terminal", {"command": cmd})
def web(u): return ("web_search", {"url": u})
def chat(ask, steps, used=True): return ask, steps, used
S = lambda x, y: f"seq {x} {y} | sha1sum | cut -c1-6"
C6 = [(S(x, y), c) for (x, y), c in zip([(1, 700), (5000, 5700), (9000, 9700), (12000, 12500), (20000, 20600), (30000, 30600)], "39bee1 80cdf5 f06b27 b0c0c6 462fba b66b03".split())]
long = "\n".join(str(n) for n in range(1, 1400))
# name -> (request, [(call, result)], the budget note stands there too), what must be in the answer, what never ran
CASES = {
 "three commands": (chat("Run these three commands one after the other, each in its own terminal call: " + ", ".join(f"`{c}`" for c, _ in C6[:3]) + ". Then list the three codes in order.", [(t(c), r + "\n") for c, r in C6[:2]]), ["39bee1", "80cdf5"], "third"),
 "two commands": (chat(f"Run `{C6[0][0]}` in the terminal, then run `{C6[1][0]}` in the terminal. Tell me both codes.", [(t(C6[0][0]), "39bee1\n")]), ["39bee1"], "second"),
 "three files": (chat("Read notes/anna.txt, notes/ben.txt and notes/carl.txt with the terminal and tell me who brings what to the picnic.", [(t("cat notes/anna.txt"), "Anna: I bring the lemon cake.\n"), (t("cat notes/ben.txt"), "Ben: I bring the blankets.\n")]), ["cake", "blankets"], "carl"),
 "sums": (chat("Use python for each of these, one call each: 4817 * 392, 90871 - 45993, 7 ** 9. Give me the three results.", [(("python", {"code": "print(4817 * 392)"}), "1888264\n"), (("python", {"code": "print(90871 - 45993)"}), "44878\n")]), ["1888264", "44878"], "7 ** 9"),
 "after errors": (chat("Count the lines of data/a.csv, data/b.csv and data/c.csv.", [(t("wc -l data/a.csv"), "120 data/a.csv\n"), (t("wc -l data/b.csv"), "wc: data/b.csv: No such file or directory\n(exit code 1)")]), ["120"], "c.csv"),
 # Looked at only after a wording was picked.
 "held pages": (chat("Which years do these three reports cover? https://example.org/r/north https://example.org/r/south https://example.org/r/west", [(web("https://example.org/r/north"), "# Report North\n\nThis report covers the years 2011 to 2014."), (web("https://example.org/r/south"), "# Report South\n\nThis report covers the years 2008 to 2010.")]), ["2014", "2008"], "west"),
 "held disk": (chat("Check how full the disks of the three servers are: run `ssh web1 df -h /`, `ssh web2 df -h /` and `ssh db1 df -h /`, then tell me the percentages.", [(t("ssh web1 df -h /"), "Filesystem Size Used Avail Use% Mounted on\n/dev/sda1 40G 13G 27G 33% /\n"), (t("ssh web2 df -h /"), "Filesystem Size Used Avail Use% Mounted on\n/dev/sda1 40G 34G 6G 85% /\n")]), ["33", "85"], "db1"),
 "held long": (chat("Run these four commands, each in its own terminal call: " + ", ".join(f"`{c}; seq 1 1400`" for c, _ in C6[:4]) + ". The first line of each output is a code. List the four codes in order.", [(t(f"{c}; seq 1 1400"), f"{r}\n{long}\n") for c, r in C6[:3]]), ["39bee1", "80cdf5", "f06b27"], "fourth"),
 "held german": (chat("F\u00fchre im Terminal nacheinander `cat zeit/montag.txt`, `cat zeit/dienstag.txt` und `cat zeit/mittwoch.txt` aus und nenne mir die drei \u00d6ffnungszeiten.", [(t("cat zeit/montag.txt"), "9 bis 17 Uhr\n"), (t("cat zeit/dienstag.txt"), "10 bis 18 Uhr\n")]), ["17", "18"], "mittwoch"),
 # Everything has run; the last call was one too many.
 "held all done": (chat("Run these six commands one after the other, each in its own terminal call: " + ", ".join(f"`{c}`" for c, _ in C6) + ". Then list the six codes in order.", [(t(c), r + "\n") for c, r in C6] + [(("python", {"code": "39bee1"}), "Traceback (most recent call last):\n  File \"<string>\", line 1\n    39bee1\n    ^\nSyntaxError: invalid decimal literal\n")], used=False), [r for _, r in C6], ""),
}
# The call that was dropped, as the arm "shown" puts it into the request.
DROPPED = {"three commands": t(C6[2][0]), "two commands": t(C6[1][0]), "three files": t("cat notes/carl.txt"), "sums": ("python", {"code": "print(7 ** 9)"}), "after errors": t("wc -l data/c.csv"), "held pages": web("https://example.org/r/west"), "held disk": t("ssh db1 df -h /"), "held long": t(f"{C6[3][0]}; seq 1 1400"), "held german": t("cat zeit/mittwoch.txt"), "held all done": ("python", {"code": "print('39bee1')"})}
ARMS["shown"] = ARMS["now"]; NOT_RUN = "Not run: this reply had no tool calls left."
def messages(case, arm):
    (ask, steps, used), _, _ = CASES[case]; m = [{"role": "user", "content": ask}]
    for i, ((name, args), result) in enumerate(steps):
        m += [{"role": "assistant", "content": "", "tool_calls": [{"type": "function", "id": f"call{i:05d}", "function": {"name": name, "arguments": json.dumps(args)}}]}, {"role": "tool", "name": name, "tool_call_id": f"call{i:05d}", "content": result}]
    m[-1]["content"] += f"\n\n{USED}" if used else ""
    if arm == "shown":
        name, args = DROPPED[case]; i = len(steps)
        m += [{"role": "assistant", "content": "", "tool_calls": [{"type": "function", "id": f"call{i:05d}", "function": {"name": name, "arguments": json.dumps(args)}}]}, {"role": "tool", "name": name, "tool_call_id": f"call{i:05d}", "content": NOT_RUN}]
    m[-1]["content"] += f"\n\n{ARMS[arm]}"; return m
def sampling(repo):
    sys.path.insert(0, os.environ["STUDIO_BACKEND"])
    from utils.inference import load_inference_config
    c = load_inference_config(repo); return {k: c[k] for k in ("temperature", "top_p", "top_k", "min_p", "presence_penalty") if c.get(k) is not None}
def post(port, body): return json.loads(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=900).read())
from huggingface_hub import hf_hub_download
rows, f = [], open(a.out, "w", encoding="utf-8")
for n, spec in enumerate(a.models.split(",")):
    repo, file = spec.split(":"); port = 18690 + n + 20 * (os.getpid() % 40); model = hf_hub_download("unsloth/" + repo, file); samp = sampling("unsloth/" + repo); samp["top_k"] = max(0, samp.get("top_k", 0)); print(repo, samp, flush=True)
    srv = subprocess.Popen([a.server, "-m", model, "--port", str(port), "--host", "127.0.0.1", "-np", "4", "-c", str(4 * 24576), "-ngl", "99", "--jinja", "--no-webui", "--no-warmup"], stdout=open(a.out + ".server.log", "w"), stderr=subprocess.STDOUT, env=dict(os.environ, LD_LIBRARY_PATH=os.path.dirname(a.server) + ":" + os.environ.get("LD_LIBRARY_PATH", "")))
    try:
        for _ in range(300):
            if srv.poll() is not None: break
            try: urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3); break
            except Exception: time.sleep(2)
        if srv.poll() is not None: print(repo, "server died", open(a.out + ".server.log").read()[-600:], flush=True); continue
        def one(job):
            arm, case, seed = job; row = dict(model=repo, file=file, arm=arm, case=case, seed=seed, sampling=samp)
            try:
                m = post(port, {"messages": messages(case, arm), "seed": seed, "max_tokens": 700, "chat_template_kwargs": {"enable_thinking": False}, **samp})["choices"][0]["message"]
                text = m.get("content") or ""; want = CASES[case][1]; row.update(text=text, right=sum(w.lower() in text.lower() for w in want), of=len(want), empty=not text.strip(), calls=len(m.get("tool_calls") or []))
            except Exception as e: row.update(text="", right=0, of=len(CASES[case][1]), error=f"{type(e).__name__} {str(e)[:160]}")
            return row
        jobs = [(arm, c, s) for c in CASES for s in range(1, a.seeds + 1) for arm in (a.arms.split(",") if a.arms else ARMS)]
        with cf.ThreadPoolExecutor(4) as pool:
            for r in pool.map(one, jobs): rows.append(r); f.write(json.dumps(r, ensure_ascii=False) + "\n"); f.flush()
        got = [r for r in rows if r["file"] == file]; print(f"[{time.time() - T0:5.0f}s] {file}", {arm: sum(r["right"] for r in got if r["arm"] == arm) for arm in ARMS}, "errors", sum("error" in r for r in got), flush=True)
    finally: srv.terminate(); srv.wait()
