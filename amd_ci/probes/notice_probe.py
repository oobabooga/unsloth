#!/usr/bin/env python3
"""Probe: does a notice in the middle of a tool run work as well at the end of the newest tool result as in a user turn of its own? Real weights, Studio's own load, the wording of Studio's notices.
Forms: user = as Studio does it (the reply as text, then a user turn); fold = the reply is taken back, the notice stands at the end of the newest result; reply = the call stays and the notice is its result."""
import argparse, json, os, re, subprocess, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
ap = argparse.ArgumentParser()
ap.add_argument("--state", required=True); ap.add_argument("--checkout", required=True, type=Path); ap.add_argument("--out", required=True, type=Path)
ap.add_argument("--models", required=True); ap.add_argument("--seeds", type=int, default=8); ap.add_argument("--think", default="0,1"); ap.add_argument("--child", default=""); ap.add_argument("--limit-min", type=float, default=100); ap.add_argument("--cases", default=""); ap.add_argument("--forms", default="user,fold,reply"); ap.add_argument("--max-new", type=int, default=1500)
a = ap.parse_args(); T0 = time.time()
if not a.child:
    from compact_model_eval import pin_llama_cpp
    os.environ["INSTALL_STUDIO_HOME"] = os.environ.get("UNSLOTH_STUDIO_HOME", ""); home = a.out.resolve().parent / f"noticehome_{a.state}"; home.mkdir(parents=True, exist_ok=True); rows = []; logs = []
    env = dict(os.environ, UNSLOTH_LLAMA_CPP_PATH=pin_llama_cpp(), UNSLOTH_STUDIO_HOME=str(home), PYTHONUNBUFFERED="1"); env.setdefault("HF_HOME", str(Path(os.environ.get("AMD_CI_WORK", str(home))) / "hf")); n = len(a.models.split(","))
    for i, m in enumerate(a.models.split(",")):
        f = a.out.resolve().parent / f"notice_{a.state}_{i}.json"; left = (a.limit_min - (time.time() - T0) / 60) / (n - i)
        p = subprocess.run([sys.executable, __file__, "--state", a.state, "--checkout", str(a.checkout), "--out", str(f), "--models", m, "--seeds", str(a.seeds), "--think", a.think, "--forms", a.forms, "--cases", a.cases, "--max-new", str(a.max_new), "--limit-min", str(left), "--child", "1"], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
        print("\n".join(x[:1200] for x in p.stdout.splitlines() if x.startswith(("LOADED", "FATAL", "BUDGET", "SUM", "BAD")) or "Error" in x), flush=True)
        if p.returncode: print(p.stdout[-2500:])
        logs.append(f"{m} rc {p.returncode}"); rows += json.loads(f.read_text()) if f.exists() else []
    a.out.write_text(json.dumps(dict(state=a.state, ran=logs, rows=rows), indent=1)); sys.exit(0)
B = a.checkout.resolve() / "studio/backend"; os.chdir(B); sys.path.insert(0, str(B))
import httpx
from huggingface_hub import hf_hub_download
from core.inference.llama_cpp import GgufLoadIntent
from core.inference.tool_loop_controller import _noop_result, tool_call_limit_nudge
from core.inference.tool_call_parser import reprompt_to_act_message
import routes.inference as R
repo, file, *x = a.models.split(":"); path = hf_hub_download(repo, file); rows = []; b = R.get_llama_cpp_backend()
ok = b.load_model(GgufLoadIntent(model_identifier=repo, gguf_path=path, n_ctx=16384, disable_vision=True, n_parallel=1)); print("LOADED", ok, repo, b._effective_context_length, "gpu", getattr(b, "_gpu_offload_active", None), flush=True); assert ok
C = httpx.Client(timeout=900, headers=getattr(b, "_auth_headers", None) or {})
fn = lambda name, text, **p: {"type": "function", "function": {"name": name, "description": text, "parameters": {"type": "object", "properties": {k: {"type": v} for k, v in p.items()}, "required": list(p)}}}
TOOLS = [fn("read_log", "Read one numbered log file.", number="integer"), fn("terminal", "Run a shell command.", command="string")]
code = lambda k, s: f"Q{(k * 7919 + s * 131 + 1234) % 9000 + 1000}"
def log(k, s): return "\n".join([f"2026-12-20 04:{i // 60:02}:{i % 60:02} job-{k} worker finished step {i * 7 + k} without errors" for i in range(14)] + [f"ALERT disk {code(k, s)} is failing"])
class Run:
    def __init__(self, ask, s, think): self.ms = [dict(role="system", content="You are a careful assistant. Use the tools to look things up; never guess."), dict(role="user", content=ask)]; self.s, self.think, self.n = s, think, 0
    def call(self, *calls, thought="", text="", results=None):
        cs = []
        for name, args in calls: self.n += 1; cs.append(dict(id=f"call{self.n:05d}", type="function", function=dict(name=name, arguments=json.dumps(args))))
        m = dict(role="assistant", content=text, tool_calls=cs)
        if self.think: m["reasoning_content"] = thought or f"The user wants the failing disks. I read the next log now."
        self.ms.append(m)
        for i, c in enumerate(cs): self.ms.append(dict(role="tool", name=c["function"]["name"], tool_call_id=c["id"], content=results[i] if results else log(json.loads(c["function"]["arguments"]).get("number", 0), self.s)))
    def noop(self, form, notice, call=None, text=""):
        thought = "I am not sure about this one. I look again." if self.think else ""
        if form == "fold" or form == "reply" and not call: self.ms[-1] = {**self.ms[-1], "content": self.ms[-1]["content"] + "\n\n" + notice}
        elif form == "reply": self.call(call, thought=thought, text=text, results=[notice])
        else:
            said = "\n".join(filter(None, [thought, text]))
            if said: self.ms.append(dict(role="assistant", content=said))
            self.ms.append(dict(role="user", content=notice))
ASK = "Read the logs {} with read_log and tell me the failing disk of each log. Read every log once, then answer with a list."
R_ = lambda k: ("read_log", {"number": k})
def start_dup(r, form): [r.call(R_(k)) for k in (1, 2, 3)]; r.noop(form, _noop_result("duplicate", "read_log"), R_(3))
def start_dup_text(r, form): [r.call(R_(k)) for k in (1, 2, 3)]; r.noop(form, _noop_result("duplicate", "read_log"), R_(3), text="Let me read that log.")
def start_end(r, form): [r.call(R_(k)) for k in (1, 2, 3)]; r.noop(form, _noop_result("duplicate", "read_log"), R_(2))
def start_name(r, form): [r.call(R_(k)) for k in (1, 2)]; r.noop(form, _noop_result("disabled", "open_file", tool_names=("read_log", "terminal")), ("open_file", {"path": "log3"}))
def start_act(r, form): [r.call(R_(k)) for k in (1, 2)]; r.noop(form, reprompt_to_act_message("read_log or terminal"), None, text="I will now read the next log file.")
def start_cap(r, form): r.call(*[R_(k) for k in range(1, 9)]); r.noop(form, tool_call_limit_nudge([dict(function=dict(name="read_log", arguments=json.dumps({"number": k}))) for k in (9, 10, 11)], 8)["content"])
def start_mixed(r, form):   # a batch: one log is read, the shell call beside it had run before
    r.call(("terminal", {"command": "ls logs"}), results=["log1 log2 log3 log4 log5"]); r.call(R_(1)); r.call(R_(2)); r.call(R_(3)); r.noop(form, _noop_result("duplicate", "terminal"), None)
def start_other(r, form): r.call(("terminal", {"command": "ls logs"}), results=["log1 log2 log3 log4 log5"]); [r.call(R_(k)) for k in (1, 2)]; r.noop(form, _noop_result("duplicate", "terminal"), ("terminal", {"command": "ls logs"}))
CASES = {"batch, another tool repeated": (start_mixed, 5), "another tool repeated": (start_other, 4), "repeat, logs left": (start_dup, 5), "repeat with text, logs left": (start_dup_text, 5), "repeat, all read": (start_end, 3), "wrong name": (start_name, 4), "announced only": (start_act, 4), "calls over the limit": (start_cap, 11)}
if a.cases: CASES = {k: v for k, v in CASES.items() if any(x in k for x in a.cases.split("+"))}
def go(case, form, seed, think):
    begin, last = CASES[case]; s = seed * 17 + len(case); r = Run(ASK.format(f"1 to {last}"), s, think); begin(r, form); seen = {json.loads(c["function"]["arguments"]).get("number") for m in r.ms for c in m.get("tool_calls") or []}
    want = [code(k, s) for k in range(1, last + 1)]; row = dict(model=repo, case=case, form=form, seed=seed, think=think, repeats=0, steps=0, first=None, prompt_n=0, cache_n=0); got = ""
    again = 0
    for step in range(12):
        body = dict(messages=r.ms, tools=TOOLS, temperature=0.7, top_p=0.95, seed=seed * 100 + step, max_tokens=a.max_new, cache_prompt=True, tool_choice="none" if again > 1 else "auto", chat_template_kwargs={"enable_thinking": bool(think)})
        q = C.post(b.base_url + "/v1/chat/completions", json=body)
        if q.status_code != 200: row["error"] = q.text[:200]; break
        d = q.json(); m = d["choices"][0]["message"]; t = d["timings"]; row["steps"] += 1; row["prompt_n"] += t.get("prompt_n") or 0; row["cache_n"] += t.get("cache_n") or 0
        if step == 0: row["first_prompt_n"], row["first_cache_n"] = t.get("prompt_n"), t.get("cache_n")
        cs = m.get("tool_calls") or []
        def num(c):
            try: return int(json.loads(c["function"]["arguments"]).get("number"))
            except Exception: return None
        if step == 0: row["first"] = "answer" if not cs else "repeat" if any(num(c) in seen for c in cs) else "new"
        if not cs: got = m.get("content") or ""; row["finish"] = d["choices"][0].get("finish_reason"); break
        row["repeats"] += sum(num(c) in seen for c in cs)
        if len(cs) == 1 and num(cs[0]) in seen and num(cs[0]) is not None:
            again += 1; r.noop(form, _noop_result("duplicate", "read_log", final=again > 1), R_(num(cs[0])), text=m.get("content") or ""); continue
        seen |= {num(c) for c in cs}
        r.ms.append({k: v for k, v in dict(role="assistant", content=m.get("content") or "", tool_calls=cs, reasoning_content=m.get("reasoning_content")).items() if v})
        for c in cs: k = num(c); r.ms.append(dict(role="tool", name=c["function"]["name"], tool_call_id=c["id"], content=log(k, s) if k and c["function"]["name"] == "read_log" and k <= last else "Error: no such file."))
    row.update(right=sum(w in got for w in want), of=len(want), answer=got[:300]); return row
thinks = [int(t) for t in a.think.split(",")]
if not getattr(b, "_supports_reasoning", False): thinks = [0]
for seed in range(1, a.seeds + 1):
    for think in thinks:
        for case in CASES:
            if time.time() - T0 > a.limit_min * 60: print("BUDGET at seed", seed); break
            for form in a.forms.split(","):
                rows.append(go(case, form, seed, think)); a.out.write_text(json.dumps(rows))
                if rows[-1].get("error"): print("BAD", json.dumps(rows[-1])[:600], flush=True)
for think in thinks:
    for case in CASES:
        for form in a.forms.split(","):
            g = [r for r in rows if (r["think"], r["case"], r["form"]) == (think, case, form)]
            if g: print("SUM", json.dumps(dict(model=repo, think=think, case=case, form=form, n=len(g), right=f"{sum(r['right'] for r in g)}/{sum(r['of'] for r in g)}", first={k: sum(r["first"] == k for r in g) for k in ("new", "repeat", "answer")}, repeats=sum(r["repeats"] for r in g), processed=sum(r["prompt_n"] for r in g))))
b.unload_model(); os._exit(0)
