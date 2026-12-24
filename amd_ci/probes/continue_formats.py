"""Can llama-server carry on a half-written tool call in every template's own format?  The call's raw text is the last
assistant message's content, with continue_final_message; the new argument characters must simply follow the old ones."""
import argparse, glob, json, os, re, subprocess, sys, time, urllib.request
ap = argparse.ArgumentParser(); ap.add_argument("--models", required=True); ap.add_argument("--tools", default="tool_word_sets.json"); ap.add_argument("--server", default=""); ap.add_argument("--build", default="cpu"); ap.add_argument("--out", default="formats.jsonl"); ap.add_argument("--ngl", default="0"); ap.add_argument("--then", default="")
a = ap.parse_args(); T0 = time.time()
if not a.server:
    tag = "b13171-mix-036ab38"
    if not os.path.isdir("llama"):
        os.makedirs("llama"); subprocess.run(f"curl -fsSL --retry 4 'https://github.com/unslothai/llama.cpp/releases/download/{tag}/app-{tag}-linux-x64-{a.build}.tar.gz' | tar xz -C llama", shell=True, check=True)
    a.server = os.path.abspath(glob.glob("llama/**/llama-server", recursive=True)[0]); os.chmod(a.server, 0o755)
TOOLS = [t for t in json.load(open(a.tools))["at4k"] if t["function"]["name"] in ("edit_file", "python", "terminal")]
MARK, TEXT = "@@HERE@@", "@@TEXT@@"
HTML = '<!DOCTYPE html>\n<html lang="en">\n<head>\n  <title>Caf\u00e9 \U0001F600</title>\n</head>\n<body>\n  <h1 class="big">Hello</h1>\n  <p>This page says "hel'
CASES = {
 "nested": ("edit_file", {"path": "hello.py", "edits": [{"old_string": "", "new_string": "def one():\n    return 1\n\ndef two():\n    return 2\n\ndef three():\n    ret" + MARK}]}, "Write hello.py with functions one, two and three that return 1, 2 and 3.", "I'll write the file."),
 "string": ("python", {"code": "import math\n\nprint(\"pi is\", ma" + MARK}, "Print the value of pi with python.", ""),
 "newline": ("python", {"code": "for i in range(3):\n    print(\"line\", i)\n" + MARK}, "Print three numbered lines with python, then print done.", ""),
 "command": ("terminal", {"command": "ls -la && echo \"fin" + MARK}, "List the files and then echo finished.", "Listing the files."),
 "second": ("python", {"code": "import os\n\nprint(len(os.listdir(\".\")), \"fi" + MARK}, "List the files, and in the same turn use python to print how many files there are.", "", ("terminal", {"command": "ls -la"})),
 "html": ("edit_file", {"path": "index.html", "edits": [{"old_string": "", "new_string": HTML + MARK}]}, "Create index.html, a small page with a heading that says Hello and a paragraph that says \"hello world\".", ""),
}
rows, f = [], open(a.out, "w")
def api(port, path, body, stream=False):
    r = urllib.request.Request(f"http://127.0.0.1:{port}{path}", json.dumps(body).encode(), {"Content-Type": "application/json"}); return urllib.request.urlopen(r, timeout=1500)
for n, spec in enumerate(a.models.split(",")):
    repo, file = spec.split(":"); port = 18390 + n
    from huggingface_hub import hf_hub_download
    try: model = file if os.path.exists(file) else hf_hub_download(repo, file)
    except Exception as e: print(repo, "download", type(e).__name__, flush=True); continue
    srv = subprocess.Popen([a.server, "-m", model, "--port", str(port), "--host", "127.0.0.1", "-np", "1", "-c", "8192", "-ngl", a.ngl, "--jinja", "--no-webui", "--no-warmup"], stdout=open("server.log", "w"), stderr=subprocess.STDOUT, env=dict(os.environ, LD_LIBRARY_PATH=os.path.dirname(a.server) + ":" + os.environ.get("LD_LIBRARY_PATH", "")))
    try:
        for _ in range(300):
            if srv.poll() is not None: print(repo, "server died", open("server.log").read()[-800:], flush=True); break
            try: urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3); break
            except Exception: time.sleep(2)
        if srv.poll() is not None: continue
        for think in (False, True):
            for case, (tool, args, ask, text, *more) in CASES.items():
                row = dict(model=repo, case=case, think=think)
                try:
                    kw = {"enable_thinking": think}; call = {"role": "assistant", "content": TEXT, "tool_calls": [{"id": f"call_abc123de{k_}", "type": "function", "function": {"name": n_, "arguments": json.dumps(a_)}} for k_, (n_, a_) in enumerate([*more, (tool, args)])]}
                    whole = json.loads(api(port, "/apply-template", {"messages": [{"role": "user", "content": ask}, call, *[{"role": "tool", "tool_call_id": c_["id"], "name": c_["function"]["name"], "content": "ok"} for c_ in call["tool_calls"]]], "tools": TOOLS, "chat_template_kwargs": kw, "add_generation_prompt": False}).read())["prompt"]
                    if TEXT in whole and MARK in whole.split(TEXT, 1)[1]: raw = whole.split(TEXT, 1)[1].split(MARK, 1)[0]
                    else: row["error"] = f"no markers: text {TEXT in whole} mark {MARK in whole}: {whole[-200:]!r}"; raise KeyError
                    raw = text + raw if text else raw.lstrip("\n"); row["raw"] = raw[-300:]; row["opens"] = raw[:90]
                    last = {"role": "assistant", "content": raw}
                    if think: last["reasoning_content"] = "The user wants this done. I will make one call."
                    body = {"messages": [{"role": "user", "content": ask}, last], "tools": TOOLS, "continue_final_message": True, "add_generation_prompt": False, "chat_template_kwargs": kw, "max_tokens": 160, "temperature": 0.0, "stream": True}
                    deltas, new, leak, fin, thought = [], "", "", None, ""
                    for line in api(port, "/v1/chat/completions", body):
                        line = line.decode().strip()
                        if not line.startswith("data: ") or line == "data: [DONE]": continue
                        d = json.loads(line[6:])
                        if d.get("error"): row["error"] = str(d["error"])[:300]
                        for c in d.get("choices") or []:
                            fin = c.get("finish_reason") or fin; dl = c.get("delta") or {}
                            if dl.get("tool_calls"): deltas.append(dl["tool_calls"])
                            for tc in dl.get("tool_calls") or []:
                                if tc.get("index", 0) == len(more): new += (tc.get("function") or {}).get("arguments") or ""
                            leak += dl.get("content") or ""; thought += dl.get("reasoning_content") or ""
                    before = json.dumps(args, ensure_ascii=False).split(MARK, 1)[0]; row.update(finish=fin, new=new[:300], first=deltas[:3], leak=leak[:200], thought=thought[:80], calls=max([tc.get("index", 0) for d in deltas for tc in d] or [-1]) + 1)
                    try:
                        joined = json.loads(before + new); row["parses"] = True
                        def leaf(v):
                            while not isinstance(v, str): v = v[-1] if isinstance(v, list) else (v.get("new_string") or v.get("code") or v.get("command") or v.get("edits"))
                            return v
                        row["value"] = leaf(joined)[-160:]; row["kept"] = leaf(joined).startswith(leaf(args).split(MARK)[0])
                    except Exception as e: row["parses"] = False; row["why"] = f"{type(e).__name__} {str(e)[:80]}"
                except urllib.error.HTTPError as e: row["error"] = f"HTTP {e.code} {e.read()[:300]!r}"
                except KeyError: pass
                except Exception as e: row["error"] = f"{type(e).__name__} {str(e)[:200]}"
                rows.append(row); f.write(json.dumps(row, ensure_ascii=False) + "\n"); f.flush()
                print(f"[{time.time()-T0:5.0f}s] {repo.split('/')[1][:26]:26} think={int(think)} {case:8} parses={row.get('parses')} kept={row.get('kept')} finish={row.get('finish')} leak={row.get('leak','')[:40]!r} new={row.get('new','')[:70]!r} {row.get('error','')[:160]} {row.get('why','')}", flush=True)
    finally: srv.terminate(); srv.wait()
print("\nmodel                      parses of 10")
for m in dict.fromkeys(r["model"] for r in rows): print(f"{m.split('/')[1][:30]:30} {sum(bool(r.get('parses')) for r in rows if r['model']==m)}  errors {sum(bool(r.get('error')) for r in rows if r['model']==m)}")
if a.then: print(subprocess.run(a.then.replace("SERVER", a.server), shell=True).returncode)
