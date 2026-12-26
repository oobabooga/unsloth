#!/usr/bin/env python3
"""Probe: chats of several turns with thinking on, sent as the chat page sends them (earlier thoughts included). Right answers, tokens read, time and compactions."""
import argparse, copy, json, os, random, re, subprocess, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
ap = argparse.ArgumentParser()
ap.add_argument("--state", required=True); ap.add_argument("--checkout", required=True, type=Path); ap.add_argument("--out", required=True, type=Path)
ap.add_argument("--models", required=True); ap.add_argument("--ctx", default="8192"); ap.add_argument("--seeds", default="1,2"); ap.add_argument("--cases", default="code,orders,thought,plain,control")
ap.add_argument("--head-env", default=""); ap.add_argument("--base-env", default=""); ap.add_argument("--child", default=""); ap.add_argument("--extra", default=""); ap.add_argument("--second-arm", default=""); ap.add_argument("--chat-steps", type=int, default=0); ap.add_argument("--secret", type=int, default=1); ap.add_argument("--limit-min", type=float, default=90)
a = ap.parse_args(); T0 = time.time()
if not a.child:
    from compact_model_eval import pin_llama_cpp
    os.environ["INSTALL_STUDIO_HOME"] = os.environ.get("UNSLOTH_STUDIO_HOME", ""); rows = []; logs = []; pin = pin_llama_cpp(); todo = [(m.split("@")[0], x, arm, (m.split("@") + ["", ""])[2]) for x in a.ctx.split(",") for m in a.models.split(",") if "@" not in m or m.split("@")[1] == x for arm in ([a.state] + (["part2"] if a.state == "head" and a.second_arm and a.second_arm in m else []))]; todo.sort(key=lambda x: bool(x[3])); weight = [x[3].count(":") or 15 for x in todo]; second = []
    full = (a.seeds, a.extra)
    for i, (m, a.ctx, arm, only) in enumerate(todo):
        a.seeds, a.extra = ("", only.replace("+", ",")) if only else full
        home = a.out.resolve().parent / f"keephome_{a.state}_{i}"; home.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ, UNSLOTH_LLAMA_CPP_PATH=pin, UNSLOTH_STUDIO_HOME=str(home), PYTHONUNBUFFERED="1", RAG_EMBED_DEVICE="cpu", RAG_EMBED_BACKEND="sentence-transformers", TOKENIZERS_PARALLELISM="false"); env.setdefault("HF_HOME", str(Path(os.environ.get("AMD_CI_WORK", str(home))) / "hf"))
        env.update(x.split("=", 1) for x in (a.head_env if a.state == "head" else a.base_env).split(",") if x); env.update(P_ARM=arm, P_ORDER="0" if arm == "part2" else "1")
        f = a.out.resolve().parent / f"keep_{a.state}_{i}.json"; left = (a.limit_min - (time.time() - T0) / 60) * weight[i] / sum(weight[i:])
        cmd = [sys.executable, __file__, "--child", "1", "--out", str(f), "--models", m, "--limit-min", str(left)] + [x for k in ("state", "checkout", "ctx", "seeds", "cases", "extra", "chat_steps", "secret") for x in ("--" + k.replace("_", "-"), str(getattr(a, k)))]
        p = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
        print("\n".join(x[:500] for x in p.stdout.splitlines() if x.startswith(("LOADED", "SAMPLING", "TREE", "BUDGET", "ROW", "ERR")))[-60000:], flush=True)
        if p.returncode: print(p.stdout[-3000:])
        logs.append(f"{m} {a.ctx} {arm} rc {p.returncode}"); (second if arm == "part2" else rows).extend(json.loads(f.read_text()) if f.exists() else [])
    a.out.write_text(json.dumps(dict(state=a.state, ran=logs, rows=rows, rows_part2=second), indent=1)); sys.exit(0)
a.ctx = int(a.ctx); B = a.checkout.resolve() / "studio/backend"; os.chdir(B); sys.path.insert(0, str(B))
from huggingface_hub import hf_hub_download
from core.inference import tools as T_, llama_cpp as L_
from core.inference.llama_cpp import GgufLoadIntent
import routes.inference as R
from storage import studio_db
from auth.authentication import authenticated_via_api_key, get_current_subject
from fastapi import FastAPI
from fastapi.testclient import TestClient
repo, file = a.models.split(":"); path = hf_hub_download(repo, file); parts = int((re.findall(r"-00001-of-(\d+)", file) or [1])[0]); [hf_hub_download(repo, file.replace("-00001-of-", f"-{i:05d}-of-")) for i in range(2, parts + 1)]; rows = []; b = R.get_llama_cpp_backend(); print("TREE", L_.__file__, flush=True)
from core.inference.chat_templates import resolve_effective_chat_template_override as own
ok = b.load_model(GgufLoadIntent(model_identifier=repo, gguf_path=path, n_ctx=a.ctx, disable_vision=True, n_parallel=1, chat_template_override=own(model_identifier=repo, user_override=None))); assert ok
KEEP = bool(b.preserve_thinking_default) if b.supports_preserve_thinking else None
def page_sampling():
    from utils.inference import load_inference_config
    c = load_inference_config(repo); s = {k: c[k] for k in ("temperature", "top_p", "top_k", "min_p", "presence_penalty") if c.get(k) is not None}
    if "qwen3" in repo.lower(): s.update(temperature=0.6, top_p=0.95, top_k=20, min_p=0.0)
    return s
SAMPLE = page_sampling(); effort = getattr(b, "_reasoning_effort_default", None)
THINK = dict(enable_thinking=True, **({"reasoning_effort": effort} if effort else {}), **({} if KEEP is None else {"preserve_thinking": KEEP}))
print("LOADED", repo, b._effective_context_length, "gpu", getattr(b, "_gpu_offload_active", None), "THINK", THINK, "SAMPLING", SAMPLE, flush=True)
told, chunks, ASKED, SENT = [], b._iter_text_cancellable, [""], []
def notices(response):
    """User turns Studio put behind the question of this run, and the thoughts of this run that stand before the last of them."""
    try: ms = json.loads(response.request.read())["messages"]
    except Exception: return [-1, -1]
    SENT.append(ms)
    text = lambda m: m["content"] if isinstance(m.get("content"), str) else json.dumps(m.get("content"))
    at = [i for i, m in enumerate(ms) if m["role"] == "user"]; q = max([i for i in at if ASKED[0][:60] in text(ms[i])] or at[:1] or [0]); own = [i for i in at if i > q]
    return [len(own), sum(len(m.get("reasoning_content") or "") for m in ms[q:own[-1]]) if own else 0]
over = lambda: 0 < a.chat_steps <= len(told)
def heard(*x, **k):
    tail, found = "", None; extra = notices(x[0] if x else k.get("response")); stop = k.get("cancel_event") or (x[1] if len(x) > 1 else None)
    if over() and stop is not None: stop.set()  # one endless chat must not take the time of the others
    try:
        for text in chunks(*x, **k):
            tail = (tail + (text if isinstance(text, str) else text.decode("utf-8", "replace")))[-6000:]; m = [re.findall(rf'"{n}":\s*([\d.]+)', tail) for n in ("cache_n", "prompt_n", "prompt_ms", "predicted_n")]
            if m[1]: found = [float((v or ["0"])[-1]) for v in m]
            yield text
    finally:
        if found: told.append(found + extra)
b._iter_text_cancellable = heard
app = FastAPI(); app.include_router(R.router, prefix="/v1"); app.dependency_overrides[get_current_subject] = lambda: "unsloth"; app.dependency_overrides[authenticated_via_api_key] = lambda: False; C = TestClient(app)
class Chat:
    """The chat as the page keeps it: every request sends the whole of it, each thought beside the message it led to."""
    def __init__(self, tid, tools):
        self.tid, self.tools, self.hist, self.n, self.turns, self.thoughts = tid, tools, [], 0, [], []
        studio_db.upsert_chat_thread({"id": tid, "title": "t", "modelType": "base", "modelId": repo, "createdAt": 1})
        self.dir = Path(T_._get_workdir(tid)); self.dir.mkdir(parents=True, exist_ok=True)
    def row(self, role, parts, meta=None):
        self.n += 1
        studio_db.upsert_chat_message({"id": f"{self.tid}-{self.n}", "threadId": self.tid, "role": role, "content": parts, "createdAt": self.n + 1, "parentId": f"{self.tid}-{self.n - 1}" if self.n > 1 else None, **({"metadata": meta} if meta else {})})
    def ask(self, text):
        if over(): self.hist.append({"role": "user", "content": text}); return ""
        self.hist.append({"role": "user", "content": text}); self.row("user", [{"type": "text", "text": text}]); at, t0 = len(told), time.time()
        ASKED[0] = text; body = dict(model=repo, stream=True, messages=[{"role": "system", "content": "You are a helpful assistant."}, *copy.deepcopy(self.hist)], thread_id=self.tid, session_id=self.tid, permission_mode="full", bypass_permissions=True, sandbox_level="low", background_tool_calls=False, context_overflow="truncate_oldest", enable_tools=bool(self.tools), enabled_tools=self.tools, **THINK, **SAMPLE)
        out, cur, thought, trunc, calls, args, cut, err, rnd = [], "", "", {}, {}, {}, 0, "", None
        def split(cur, thought):
            for m in re.findall(r"<think>(.*?)(?:</think>|$)", cur, re.S): thought += m
            return re.sub(r"<think>.*?(?:</think>|$)", "", cur, flags=re.S).strip(), thought.strip()
        def flush():
            nonlocal cur, thought
            c, t = split(cur, thought); cur = thought = ""
            if t: self.thoughts.append(t)
            return c, ({"reasoning_content": t} if t else {})
        with C.stream("POST", "/v1/chat/completions", json=body, headers={"X-Unsloth-Events": "1"}) as r:
            if r.status_code != 200: err = r.read().decode()[:300]; print("ERR", r.status_code, err, flush=True)
            else:
                for line in r.iter_lines():
                    if not line.startswith("data: ") or line == "data: [DONE]": continue
                    e = json.loads(line[6:])
                    if e.get("error"): err = str(e["error"])[:300]; print("ERR", err, flush=True)
                    if e.get("context_truncated"): trunc.update(e["context_truncated"]); cut += 1
                    if e.get("type") == "tool_start": args[e["tool_call_id"]] = e.get("arguments") or args.get(e["tool_call_id"]) or {}
                    elif e.get("type") == "tool_end":
                        i = e["tool_call_id"]; calls[i] = m = {"role": "tool", "tool_call_id": i, "name": e["tool_name"], "content": str(e.get("result") or "") or "(no output)"}
                        c, t = flush(); call = {"id": i, "type": "function", "function": {"name": e["tool_name"], "arguments": json.dumps(args.get(i, {}))}}; k = (e.get("provenance") or {}).get("round_id")
                        if out and k is not None and k == rnd and not c and not t: out[start]["tool_calls"].append(call); out.append(m)
                        else: start = len(out); out += [{"role": "assistant", "content": c or None, **t, "tool_calls": [call]}, m]
                        rnd = k
                    elif e.get("type") == "tool_model_note" and e["tool_call_id"] in calls: calls[e["tool_call_id"]]["extra_content"] = {"tool_model_suffix": e["suffix"]}
                    for c in e.get("choices") or []: d = c.get("delta") or {}; cur += d.get("content") or ""; thought += d.get("reasoning_content") or ""
        said, t = flush()
        if said or t: out.append({"role": "assistant", "content": said or t["reasoning_content"], **t})
        self.hist += out; parts = []
        for m in out:
            if m.get("reasoning_content"): parts.append({"type": "reasoning", "text": m["reasoning_content"]})
            if m["role"] == "assistant" and m.get("content"): parts.append({"type": "text", "text": m["content"]})
            for c in m.get("tool_calls") or []: parts.append({"type": "tool-call", "toolCallId": c["id"], "toolName": c["function"]["name"], "args": json.loads(c["function"]["arguments"]), "argsText": c["function"]["arguments"], "result": calls[c["id"]]["content"]})
        self.row("assistant", parts, {"contextTruncation": trunc} if trunc else {"status": "ok"}); got = told[at:]
        # A step whose prompt keeps less than the request before it had (minus the answer) read earlier text again.
        self.turns.append(dict(ask=text[:80], said=said[-300:], err=err, cut=cut, trunc=dict(trunc), calls=len(calls), secs=round(time.time() - t0, 1), steps=[[int(x) for x in g] for g in got], think=len("".join(m.get("reasoning_content", "") for m in out)), breaks=sum(y[0] + 600 < x[0] + x[1] for x, y in zip(got, got[1:])), notices=sum(y[4] > x[4] for x, y in zip(got, got[1:])), lost=sum(y[4] > x[4] and y[5] > 0 for x, y in zip(got, got[1:])), notice_read=sum(int(y[1]) for x, y in zip(got, got[1:]) if y[4] > x[4]), step_read=sorted(int(y[1]) for x, y in zip(got, got[1:]) if y[4] <= x[4])))
        return said
num = lambda s: [float(x.replace(",", "")) for x in re.findall(r"-?\d[\d,]*(?:\.\d+)?", s)]
last = lambda s, v: any(abs(x - v) < 0.006 for x in num(s)[-3:])
has = lambda s, v: any(abs(x - v) < 0.006 for x in num(s))
PROJECTS = [
 ("stock.py", [("Write a file stock.py with a class Stock. add(name, qty, price) adds pieces (a second add of the same name adds to the quantity and sets the new price), remove(name, qty) takes pieces away and raises ValueError when there are not enough, total() gives the value of everything. Test it, then tell me in one sentence that it works.", ["s=Stock();s.add('a',2,3.0);s.add('a',1,4.0);assert abs(s.total()-12)<1e-6", "s=Stock();s.add('a',2,3.0)\ntry: s.remove('a',3)\nexcept ValueError: pass\nelse: raise AssertionError", "s=Stock();s.add('a',2,3.0);s.remove('a',2);assert abs(s.total())<1e-6"]),
  ("Add a method discount(name, percent): that item then counts with the lower price in total(). A later add() of the same name ends its discount.", ["s=Stock();s.add('a',2,10.0);s.add('b',1,5.0);s.discount('a',25);assert abs(s.total()-20)<1e-6", "s=Stock();s.add('a',2,10.0);s.discount('a',50);s.add('a',1,10.0);assert abs(s.total()-30)<1e-6"]),
  ("Add save(path) and a class method load(path) with JSON. Discounts must survive.", ["import os,tempfile\np=os.path.join(tempfile.mkdtemp(),'x.json');s=Stock();s.add('a',2,10.0);s.add('b',3,1.0);s.discount('a',25);s.save(p);t=Stock.load(p);assert abs(t.total()-18)<1e-6;t.add('a',1,10.0);assert abs(t.total()-33)<1e-6"]),
  ("Add report(): a list of strings 'name: qty x price' with the price after the discount and two decimals, the highest value first, equal values by name. Items with quantity 0 are left out.", ["s=Stock();s.add('b',2,5.0);s.add('a',1,10.0);s.add('c',4,10.0);s.add('d',1,1.0);s.remove('d',1);s.discount('c',50);r=s.report();assert r==['c: 4 x 5.00','a: 1 x 10.00','b: 2 x 5.00'],r"])]),
 ("weekplan.py", [("Write a file weekplan.py with parse(text) for lines like 'Mon 09:30-11:00 Chess'. It returns a list of tuples (day, start_minute, end_minute, title), start and end counted from midnight. Empty lines and lines that begin with # are skipped, any other wrong line raises ValueError. Test it, then tell me in one sentence that it works.", ["assert parse('Mon 09:30-11:00 Chess\\n\\n# x\\nTue 00:00-23:59 Long day')==[('Mon',570,660,'Chess'),('Tue',0,1439,'Long day')]", "for bad in ('Mon 9-10 X','Foo 09:00-10:00 X','Mon 25:00-26:00 X'):\n    try: parse(bad)\n    except ValueError: continue\n    raise AssertionError(bad)"]),
  ("Add clashes(entries): all pairs of titles that overlap on the same day, each pair in the order of the list. Entries that only touch do not clash.", ["e=parse('Mon 09:00-10:00 A\\nMon 10:00-11:00 B\\nMon 09:30-10:30 C\\nTue 09:00-10:00 D');assert [tuple(x) for x in clashes(e)]==[('A','C'),('B','C')],clashes(e)"]),
  ("An entry may run past midnight, like 'Mon 22:00-02:00 Party'. parse() then splits it into two entries with the same title, the second one on the next day (Sun goes on to Mon).", ["assert parse('Mon 22:00-02:00 Party')==[('Mon',1320,1440,'Party'),('Tue',0,120,'Party')]", "assert parse('Sun 23:00-01:00 X')[1]==('Mon',0,60,'X')", "e=parse('Mon 22:00-02:00 P\\nTue 01:00-03:00 Q');assert [tuple(x) for x in clashes(e)]==[('P','Q')]"]),
  ("Add hours(entries): a dict from title to the hours in total as a float, rounded to two decimals.", ["assert hours(parse('Mon 22:00-02:00 P\\nTue 09:00-09:20 Q\\nWed 09:00-09:20 Q'))=={'P':4.0,'Q':0.67}"])]),
 ("ledger.py", [("Write a file ledger.py with a class Ledger. post(date, account, amount) takes a date like '2026-03-05', a name and an amount in cents (an int, may be negative). balance(account) gives the sum in cents, 0 for an unknown account. A wrong date raises ValueError. Test it, then tell me in one sentence that it works.", ["l=Ledger();l.post('2026-03-05','x',500);l.post('2026-03-06','x',-200);assert l.balance('x')==300 and l.balance('y')==0", "l=Ledger()\nfor d in ('2026-13-01','2026-02-30','5.3.2026'):\n    try: l.post(d,'x',1)\n    except ValueError: continue\n    raise AssertionError(d)"]),
  ("balance() gets an optional second argument until, a date: only what was posted up to and including that day counts.", ["l=Ledger();l.post('2026-03-05','x',500);l.post('2026-03-06','x',-200);assert l.balance('x','2026-03-05')==500 and l.balance('x',until='2026-03-06')==300 and l.balance('x','2026-01-01')==0"]),
  ("Add transfer(date, source, target, amount). It raises ValueError when the amount is not positive or when the source would go below zero, and then nothing may change.", ["l=Ledger();l.post('2026-03-05','x',500);l.transfer('2026-03-06','x','y',200);assert (l.balance('x'),l.balance('y'))==(300,200)", "l=Ledger();l.post('2026-03-05','x',500)\nfor n in (501,0,-5):\n    try: l.transfer('2026-03-06','x','y',n)\n    except ValueError: continue\n    raise AssertionError(n)\nassert (l.balance('x'),l.balance('y'))==(500,0)"]),
  ("Add monthly(account): a list of (month, sum) like ('2026-03', 300) in the order of time, only months in which something was posted.", ["l=Ledger();l.post('2026-04-01','x',5);l.post('2026-03-05','x',500);l.transfer('2026-03-06','x','y',200);assert [tuple(m) for m in l.monthly('x')]==[('2026-03',300),('2026-04',5)]"])]),
]
def code_case(seed):
    """Each turn changes one program; hidden tests of this turn and of all turns before it."""
    c = Chat(f"code-{seed}", ["python", "terminal", "edit_file"]); name, turns = PROJECTS[seed % len(PROJECTS)]; got, tests = [], []
    for ask, new in turns:
        c.ask(ask + (f" The file is {name}." if tests else "")); tests += new; src = max([p for p in c.dir.rglob(name) if ".trash" not in p.parts], key=lambda p: p.stat().st_mtime, default=c.dir / name)  # some models make a folder for the project
        def run(t):
            try: return src.exists() and subprocess.run([sys.executable, "-c", f"from {name[:-3]} import *\n{t}"], cwd=src.parent, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "PYTHONPATH": str(src.parent)}, capture_output=True, timeout=20).returncode == 0
            except subprocess.TimeoutExpired: return False
        got.append((sum(map(run, tests)), len(tests)))
    return c, got
def orders_case(seed):
    """A long tool run with sums worked out in the head; reading the same rules again brings Studio's own notices into the run."""
    c = Chat(f"orders-{seed}", ["terminal"]); rng = random.Random(seed * 7); d = c.dir / "orders"; d.mkdir(exist_ok=True); n = 8 if a.ctx > 6000 else 6; tot = []
    (d / "rules.txt").write_text("Rules for the orders\nAn order with a sum of 300 or more gets 10 taken off.\nAn order with an odd number of lines gets 5 added for the packing.\nBoth can apply.\n")
    for k in range(1, n + 1):
        ls = [(rng.choice(["lamp", "chair", "clock", "table", "shelf", "carpet"]), rng.randint(2, 9), rng.randint(11, 39)) for _ in range(rng.randint(3, 5))]; s = sum(q * p for _, q, p in ls); tot.append(s - 10 * (s >= 300) + 5 * (len(ls) % 2))
        (d / f"{k}.txt").write_text(f"Order {k}\n" + "".join(f"{q} x {w} at {p} each\n" for w, q, p in ls))
    s = c.ask(f"There are {n} orders, orders/1.txt to orders/{n}.txt, and orders/rules.txt. Read the rules, then one order per step with cat. After every second order read the rules again to be sure. Work out each total in your head, without a script. When you have all of them, list the total of each order, one per line as 'order N: total'.")
    got = [(sum(bool(re.search(rf"(?i)order\W*{k}\b\W[^\n]*?\b{v}\b", s)) for k, v in enumerate(tot, 1)), n)]
    s = c.ask("Which order has the highest total? Only its number."); best = max(range(n), key=lambda i: tot[i]); got.append((int(any(tot[int(x) - 1] == tot[best] for x in num(s)[-1:] if 1 <= x <= n)), 1))
    k = 2; s = c.ask(f"What was the sum of order {k} before the rules were applied? Only the number."); raw = sum(int(m[0]) * int(m[1]) for m in re.findall(r"(\d+) x \w+ at (\d+)", (d / f"{k}.txt").read_text())); got.append((int(last(s, raw)), 1))
    s = c.ask(f"Order {n} is cancelled. What do the other orders come to together? Only the number."); got.append((int(last(s, sum(tot[:-1]))), 1)); return c, got
def thought_case(seed):
    """The question after next asks for something the answer did not say, only the thought before it; the last one can be known from nowhere else."""
    c = Chat(f"thought-{seed}", []); rng = random.Random(seed * 13); got = []
    for t in range(3):
        x, y, z, u, v, w = (rng.randint(23, 89) for _ in range(6)); A, D = x * y + z, u * v - w
        s = c.ask(f"A is {x} times {y} plus {z}. B is {u} times {v} minus {w}. Which one is larger? Answer only with the letter, not with the numbers."); got.append((int(bool(re.findall(r"\b[AB]\b", s)) and re.findall(r"\b[AB]\b", s)[-1] == ("A" if A > D else "B")), 1))
        s = c.ask("And by how much do they differ? Only the number."); got.append((int(last(s, abs(A - D))), 1))
    if not a.secret: return c, got
    c.ask("Pick a secret number with four digits for a guessing game and keep it in your thoughts. Do not tell me the number yet, just say: ready."); before = " ".join(c.thoughts[-1:])
    s = c.ask("I give up. Which number did you pick?"); picks = [x for x in re.findall(r"\b\d{4}\b", s)]; got.append((int(bool(picks) and picks[-1] in before), 1)); return c, got
def plain_case(seed):
    """Sums in a chat without tools, each turn builds on the one before."""
    c = Chat(f"plain-{seed}", []); rng = random.Random(seed * 17); got = []; n, p, h, q = rng.randint(12, 30), rng.randint(6, 19), rng.randint(3, 8), rng.randint(20, 60)
    def q1(text, v): got.append((int(last(c.ask(text + " Give the final number in the last line."), v)), 1))
    cost = n * p; q1(f"A club buys {n} shirts at {p} euros each. What do they cost?", cost); fee = cost + q; q1(f"Printing adds {q} euros for the whole order. What is it now?", fee)
    have = h * 10; q1(f"The club has {have} euros in the till and every one of its {n} members pays 9 euros. How much is missing for the shirts with printing? A negative number means money is left.", fee - have - 9 * n)
    m = n + 6; q1(f"Six more members join, they get a shirt and pay 9 euros too. Printing stays the same. How much is missing now?", m * p + q - have - 9 * m)
    q1("What would each member have to pay so that nothing is missing? Round to two decimals.", round((m * p + q - have) / m, 2)); q1("The shop takes 10 percent off the shirts, but not off the printing. What would each member have to pay now so that nothing is missing? Round to two decimals.", round((m * p * 0.9 + q - have) / m, 2)); return c, got
def sums_case(seed):
    """Sums that build on each other, no tools: the shirts of plain_case and three stories with one reading only."""
    if seed % 4 == 0: return plain_case(seed)
    c = Chat(f"sums-{seed}", []); r = random.Random(seed * 31).randint; got = []
    def q(text, v): got.append((int(last(c.ask(text + " Give the final number in the last line."), v)), 1))
    if seed % 4 == 1:
        n, b, t = r(23, 38), r(180, 340), r(6, 14); cost = lambda n, b: b + (n - n // 10) * t
        q(f"A class of {n} children goes on a trip. The bus costs {b} euros, no matter how many come. A museum ticket costs {t} euros for each child. What does the trip cost?", b + n * t)
        q("The museum gives one free ticket for every full ten children. What does the trip cost with that?", cost(n, b))
        q("The school pays 80 euros of this cost. The children share the rest equally. How much is it for each child? Round to two decimals.", round((cost(n, b) - 80) / n, 2)); m = n - 4
        q("Four children are ill and stay at home. The bus price stays the same, the rule for free tickets counts for the children who come. What does the trip cost now, before the 80 euros of the school?", cost(m, b))
        q("The school still pays its 80 euros. How much is it now for each child who comes? Round to two decimals.", round((cost(m, b) - 80) / m, 2))
        q("The bus company takes 15 percent off the bus price. How much is it now for each child who comes, still with the 80 euros of the school? Round to two decimals.", round((cost(m, b * 0.85) - 80) / m, 2))
    elif seed % 4 == 2:
        v, f, p, k = r(800, 1500), r(120, 300), r(22, 40), r(3, 9); x = f + 10 * (p - k); y = x - 15 * k
        q(f"A tank holds {v} litres and has {f} litres in it. A pump brings {p} litres per minute. After how many minutes is the tank full? Round to two decimals.", round((v - f) / p, 2))
        q(f"The tank has a leak and loses {k} litres per minute all the time, also while the pump runs. After how many minutes is it full now, from the same start? Round to two decimals.", round((v - f) / (p - k), 2))
        q("From that start, pump and leak run for 10 minutes. How many litres are in the tank then?", x)
        q("Then the pump stops and only the leak goes on for 15 minutes. How many litres are left?", y)
        q("Now the leak is closed for good and the pump runs again. After how many minutes from now is the tank full? Round to two decimals.", round((v - y) / p, 2))
        q("How many litres did the pump bring in altogether, from the very start until the tank is full?", 10 * p + v - y)
    else:
        n, c0, s, rent, w = r(60, 140), r(2, 4), r(6, 9), r(45, 95), r(7, 19); one = (n - w) * s - n * c0 - rent; m = n + 10; two = (m - w) * s - m * c0 - rent
        q(f"A bakery bakes {n} cakes in a day. Making one costs {c0} euros, and it is sold for {s} euros. What is the profit when all are sold?", n * (s - c0))
        q(f"The shop also costs {rent} euros rent per day. What is the profit of the day with that, still with all cakes sold?", n * (s - c0) - rent)
        q(f"In fact {w} of these cakes were not sold and were thrown away. What was the real profit of the day?", one)
        q("The next day the bakery bakes 10 cakes more than on the first day. Costs, price and rent stay the same, and again the same number of cakes is thrown away. What is the profit of the second day?", two)
        q("What is the profit of both days together?", one + two)
        q("How many of the cakes baked on the second day would the bakery have to sell at least, so that the second day makes no loss?", -(-(m * c0 + rent) // s))
    return c, got
def control_case(seed):
    """Logs to read, facts to keep and questions about them; earlier thoughts hold nothing that helps."""
    c = Chat(f"control-{seed}", ["terminal"]); (c.dir / "logs").mkdir(exist_ok=True); facts, got, k = [], [], 0; towns = ["Arlow", "Benwick", "Corrin", "Dunmere", "Eastvale", "Farrow", "Glenholt", "Harwick"]
    for t in range(16):
        if t % 4 == 3: what, want = facts[len(facts) // 4] if t % 8 == 7 else facts[-2]; got.append((int(want.lower() in c.ask(what).lower()), 1))
        elif t % 2 == 0:
            k += 1; v = f"Q{(k * 7919 + seed * 131 + 1234) % 9000 + 1000}"; (c.dir / f"logs/{k}.log").write_text("\n".join([f"2026-12-20 04:{i // 60:02}:{i % 60:02} job-{k} worker finished step {i * 7 + k} without errors" for i in range(12)] + [f"ALERT disk {v} is failing"]))
            c.ask(f"Read the log with the command: cat logs/{k}.log . Then tell me in one sentence which disk is failing."); facts.append((f"Which disk was failing in the log {k} that we read? Only the disk's name.", v))
        else: v = str((t * 7919 + seed * 577) % 900 + 100); town = towns[t // 2]; c.ask(f"Note for later: our shop in {town} has {v} chairs. Just say noted."); facts.append((f"How many chairs does our shop in {town} have? Only the number.", v))
    return c, got
T0 = time.time()  # the limit is for the chats, not for loading the model
for seed, cases in [(int(x), a.cases.split(",")) for x in a.seeds.split(",") if x] + [(int(x.split(":")[1]), [x.split(":")[0]]) for x in a.extra.split(",") if x]:
    for case in cases:
        if time.time() - T0 > a.limit_min * 60: print("BUDGET at", case, seed, flush=True); continue
        told.clear(); SENT.clear(); t0 = time.time(); c, got = globals()[case + "_case"](seed); s = [x for t in c.turns for x in t["steps"]]
        rows.append(dict(model=repo, ctx=b._effective_context_length, case=case, seed=seed, keep=KEEP, at_limit=over(), right=sum(g[0] for g in got), of=sum(g[1] for g in got), got=got, secs=round(time.time() - t0, 1), read=sum(x[1] for x in s), cached=sum(x[0] for x in s), read_s=round(sum(x[2] for x in s) / 1000, 1), wrote=sum(x[3] for x in s), steps=len(s), calls=sum(t["calls"] for t in c.turns), cuts=sum(t["cut"] > 0 for t in c.turns), breaks=sum(t["breaks"] for t in c.turns), errs=sum(bool(t["err"]) for t in c.turns), notices=sum(t["notices"] for t in c.turns), lost=sum(t["lost"] for t in c.turns), notice_read=sum(t["notice_read"] for t in c.turns), step_mid=(lambda v: v[len(v) // 2] if v else 0)(sorted(z for t in c.turns for z in t["step_read"])), top=max([x[0] + x[1] for x in s] or [0]), turns=c.turns)); print("ROW", json.dumps(rows[-1])[:480], flush=True); a.out.write_text(json.dumps(rows))
        try: (a.out.parent / f"chat_{os.environ['P_ARM']}_{repo.split('/')[-1]}_{a.ctx}_{case}_{seed}.json").write_text(json.dumps(c.hist, indent=1)); (a.out.parent / f"sent_{os.environ['P_ARM']}_{repo.split('/')[-1]}_{a.ctx}_{case}_{seed}.json").write_text(json.dumps(SENT))
        except OSError: pass
b.unload_model(); os._exit(0)
