"""Does a model that sees its own long call in short start it over?  One reply per recorded cut and way of showing it. Raw llama-server."""
import argparse, concurrent.futures as cf, glob, json, os, re, subprocess, sys, threading, time, urllib.request
ap = argparse.ArgumentParser()
ap.add_argument("--repo", required=True); ap.add_argument("--file", required=True); ap.add_argument("--server", required=True); ap.add_argument("--tools", required=True); ap.add_argument("--samples", required=True); ap.add_argument("--key", required=True)
ap.add_argument("--arms", default="now,tail,fold,gap,once,full"); ap.add_argument("--seeds", type=int, default=2); ap.add_argument("--slots", type=int, default=6); ap.add_argument("--n-predict", type=int, default=1100); ap.add_argument("--limit-min", type=float, default=150); ap.add_argument("--out", default="out"); ap.add_argument("--limit", type=int, default=0)
a = ap.parse_args(); T0 = time.time(); os.makedirs(a.out, exist_ok=True)
log = lambda *x: print(f"[{time.time()-T0:7.0f}s]", *x, flush=True)
TOOLS = [t for t in json.load(open(a.tools))["at4k"] if t["function"]["name"] in ("edit_file", "python", "terminal")]
from huggingface_hub import hf_hub_download
model = hf_hub_download(a.repo, a.file)
import socket
with socket.socket() as s_: s_.bind(("127.0.0.1", 0)); port = s_.getsockname()[1]
srv = subprocess.Popen([a.server, "-m", model, "--port", str(port), "--host", "127.0.0.1", "-np", str(a.slots), "-c", str(a.slots * 20480), "-ngl", "99", "--jinja", "--no-webui", "--no-warmup"], stdout=open(f"{a.out}/server.log", "w"), stderr=subprocess.STDOUT, env=dict(os.environ, LD_LIBRARY_PATH=os.path.dirname(a.server) + ":" + os.environ.get("LD_LIBRARY_PATH", "")))
def post(path, body, timeout=3600):
    r = urllib.request.Request(f"http://127.0.0.1:{port}{path}", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(r, timeout=timeout).read())
for _ in range(400):
    if srv.poll() is not None: print(open(f"{a.out}/server.log").read()[-3000:]); sys.exit("server died")
    try: urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3); break
    except Exception: time.sleep(2)
log("server up")
def from_line(text, limit):
    if len(text) <= limit: return text
    tail = text[-limit:]; line = tail.find("\n") + 1
    return tail[line:] if 0 < line <= limit // 2 else tail
def outline_at(text, limit):
    """Studio's outline: numbers of the lines it shows."""
    lines = text.split("\n"); ind = [len(l) - len(l.lstrip()) if l.strip() else None for l in lines]; levels = {}; below = 0
    for at in range(len(lines) - 1, -1, -1):
        if ind[at] is None: continue
        if len(lines[at].strip()) > 2 and (not ind[at] or below > ind[at]): levels.setdefault((ind[at], below <= ind[at]), []).append(at)
        below = ind[at]
    shown = []
    for _, level in sorted(levels.items()):
        size = sum(len(lines[at]) + 1 for at in level)
        if size <= limit: limit -= size; shown += level
    return lines, sorted(shown)
def show(arm, body, limit):
    if arm == "full" or len(body) <= limit: return body
    if arm == "tail": return from_line(body, limit)
    end = from_line(body, limit - limit // 4); lines, at = outline_at(body[:-len(end)], limit // 4 if arm in ("now", "once") else limit // 5)
    if not at: return from_line(body, limit)
    if arm == "now": return "\n".join(lines[i] for i in at) + "\n" + end
    if arm == "once": return "\n".join(lines[i] for i in at) + "\n[… all of the above is written in full; only its outline is shown here …]\n" + end
    if arm == "names":
        heads = [lines[i].strip().rstrip(":{").strip() for i in at if lines[i][:1].strip()]
        return f"[… {len(lines)} lines above, all written in full: " + " · ".join(heads) + " …]\n" + end
    if arm in ("aside", "text"): return end
    out = []
    for k, i in enumerate(at):
        gone = (at[k + 1] if k + 1 < len(at) else len(lines)) - i - 1; line = lines[i]
        if gone > 1 and arm == "fold": line += f"  […{gone} lines…]"
        out.append(line)
        if gone > 1 and arm == "gap": out.append(" " * (len(line) - len(line.lstrip()) + 4) + f"[…{gone} lines…]")
    return "\n".join(out) + "\n" + end
def edge(text):
    ls = text.split("\n"); out = []; pos = 0
    for i, l in enumerate(ls[:-1]):
        if len(l.strip()) >= 8 and not l[:1].isspace() and next((x for x in ls[i + 1:i + 4] if x.strip()), "")[:1].isspace(): out.append((pos, l.strip()))
        pos += len(l) + 1
    return out
def again(body, piece, K=2):
    """The piece holds K different opening lines in a row that the call held before."""
    seen = set(); run = []
    for pos, l in edge(body + piece):
        if pos >= len(body) - 200:
            run = run + [l] if l in seen else []
            if len(set(run)) >= K: return True
        seen.add(l)
    return False
def piece_of(raw, opening):
    end = '<|"|>' if opening.rstrip().endswith('<|"|>') else "</parameter>" if "<parameter=" in opening else None
    i = raw.find(end) if end else -1
    return (raw[:i].rstrip("\n") if i >= 0 else raw), i >= 0
def broke(s, piece, ended):
    """Whether the reply put an error in a program that had none up to its last whole function: None where that cannot be told."""
    if s["key"] == "command": return None
    def error(t):
        try: compile(t, "x", "exec"); return False
        except SyntaxError: return True
        except Exception: return None
    top = lambda t: t[: max(t.rfind("\ndef "), t.rfind("\nclass "), 0)]
    if not top(s["body"]) or error(top(s["body"])): return None
    whole = s["body"] + piece
    return error(whole if ended else top(whole))
rows, lock, out_f = [], threading.Lock(), open(f"{a.out}/rows.jsonl", "w")
def one(n, s, arm, seed):
    if time.time() - T0 > a.limit_min * 60: return
    limit = a.limit or max(s["shown"], 1200); shown = show(arm, s["body"], limit)
    spell = lambda t: json.dumps(t, ensure_ascii=False)[1:-1] if s["json"] else t
    shown = spell(shown); msg = {"role": "assistant", "content": s["opening"] + shown}
    if s.get("thought"): msg["reasoning_content"] = s["thought"]
    if arm == "aside" and len(s["body"]) > limit:
        folded = show("fold", s["body"], limit); end = show("aside", s["body"], limit)
        msg["reasoning_content"] = (s.get("thought") or "") + "\n\nWhat this call holds so far, all of it written in full:\n" + folded[: -len(end)].rstrip()
    if arm == "text" and len(s["body"]) > limit:
        folded = show("fold", s["body"], limit); end = show("text", s["body"], limit)
        msg["content"] = "What the call below holds so far, all of it written in full:\n" + folded[: -len(end)].rstrip() + "\n\n" + msg["content"]
    r = post("/apply-template", {"messages": s["conv"] + [msg], "tools": TOOLS, "continue_final_message": True, "add_generation_prompt": False, "chat_template_kwargs": {"enable_thinking": True}})["prompt"]
    if not r.endswith(shown): log("the prompt does not end in the call", s["file"], s["req"], arm, repr(r[-80:])); return
    g = post("/completion", {"prompt": r, "n_predict": a.n_predict, "temperature": 0.7, "top_p": 0.95, "top_k": 40, "min_p": 0.0, "seed": 100 * seed + n, "cache_prompt": True})
    if s["json"]:
        stop = re.search(r'(?<!\\)(?:\\\\)*"', g["content"]); piece, ended = g["content"][: stop.end() - 1] if stop else g["content"], bool(stop)
        for cut in range(8):
            try: piece = json.loads('"' + (piece[:-cut] if cut else piece) + '"', strict=False); break
            except ValueError: continue
    else: piece, ended = piece_of(g["content"], s["opening"])
    whole = s["body"] + piece; ok = None
    if ended and s["key"] != "command":
        try: compile(whole, "x", "exec"); ok = True
        except Exception: ok = False
    row = dict(n=n, model=s["model"], file=s["file"], req=s["req"], kind=s["kind"], arm=arm, seed=seed, ended=ended, again=again(s["body"], piece), parses=ok, marks=len(re.findall(r"…\]|\[…|\d+ lines…", piece)), key=s["key"], heads=len(re.findall(r"(?m)^(?:def|class) .*:\n(?=(?:def|class) )", s["body"][s["body"].rfind("\n") + 1:] + piece)), broke=broke(s, piece, ended), chars=len(piece), tokens=g.get("tokens_predicted"), prompt=g.get("tokens_evaluated"), piece=piece[:1500], tail=piece[-300:])
    with lock: rows.append(row); out_f.write(json.dumps(row, ensure_ascii=False) + "\n"); out_f.flush()
def table():
    for kinds in (("before", "earlier"), ("last", "last2")):
        print(f"\n{a.key} {'+'.join(kinds)}\n{'arm':6} replies  starts over  ended  parses of ended  marks  heads  broke  tokens")
        for arm in a.arms.split(","):
            rs = [r for r in rows if r["arm"] == arm and r["kind"] in kinds]
            if rs: print(f"{arm:6} {len(rs):7} {sum(r['again'] for r in rs):12} {sum(r['ended'] for r in rs):6} {sum(bool(r['parses']) for r in rs):7} of {sum(r['parses'] is not None for r in rs)} {sum(r['marks'] > 0 for r in rs):10} {sum(r['heads'] > 0 for r in rs):6} {sum(r['broke'] is True for r in rs)}/{sum(r['broke'] is not None for r in rs)} {sum(r['tokens'] or 0 for r in rs)/len(rs):7.0f}", flush=True)
try:
    S = [s for s in json.load(open(a.samples)) if s["model"] == a.key]; log(len(S), "cuts")
    with cf.ThreadPoolExecutor(a.slots) as ex:
        fs = [ex.submit(one, n, s, arm, seed) for seed in range(a.seeds) for n, s in enumerate(S) for arm in a.arms.split(",")]
        for i, f in enumerate(cf.as_completed(fs)):
            if f.exception(): log("ERROR", repr(f.exception())[:300])
            if i % 60 == 59: log(i + 1, "of", len(fs)); table()
    table()
finally: srv.terminate()
log("DONE")
