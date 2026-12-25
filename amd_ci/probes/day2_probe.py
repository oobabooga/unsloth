#!/usr/bin/env python3
"""Probe: a long chat of questions and a long tool run on a real model, through Studio's own chat route as the page sends them. What does the model still know, and what does llama-server read?"""
import argparse, copy, json, os, re, subprocess, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
ap = argparse.ArgumentParser()
ap.add_argument("--state", required=True); ap.add_argument("--checkout", required=True, type=Path); ap.add_argument("--out", required=True, type=Path)
ap.add_argument("--models", required=True); ap.add_argument("--ctx", default="32768"); ap.add_argument("--seeds", type=int, default=3); ap.add_argument("--cases", default="saved_chat,saved_run"); ap.add_argument("--turns", type=int, default=0); ap.add_argument("--reads", type=int, default=0); ap.add_argument("--lines", type=int, default=0)
ap.add_argument("--think", type=int, default=0); ap.add_argument("--base-env", default=""); ap.add_argument("--head-env", default=""); ap.add_argument("--child", default=""); ap.add_argument("--arm", default=""); ap.add_argument("--hint", type=int, default=0); ap.add_argument("--limit-min", type=float, default=90)
a = ap.parse_args(); T0 = time.time()
if not a.child:
    from compact_model_eval import pin_llama_cpp
    os.environ["INSTALL_STUDIO_HOME"] = os.environ.get("UNSLOTH_STUDIO_HOME", ""); rows = []; logs = []; pin = pin_llama_cpp(); trees = [("main" if a.state == "base" else "B", a.checkout.resolve())]
    if a.state == "head" and a.hint:
        import shutil; w = a.out.resolve().parent / "tree_hint"; shutil.copytree(trees[0][1], w, symlinks=True, ignore=shutil.ignore_patterns(".git", "node_modules")); subprocess.run(["git", "init", "-q"], cwd=w, check=True); subprocess.run(["git", "apply", "--whitespace=nowarn", str(HERE / "hint.diff")], cwd=w, check=True); trees.append(("B+hint", w))
    todo = [(m, x, t) for x in a.ctx.split(",") for m in a.models.split(",") for t in trees]; n = len(todo)
    for i, (m, a.ctx, (a.arm, a.checkout)) in enumerate(todo):
        home = a.out.resolve().parent / f"dayhome_{a.state}_{i}"; home.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ, UNSLOTH_LLAMA_CPP_PATH=pin, UNSLOTH_STUDIO_HOME=str(home), PYTHONUNBUFFERED="1", RAG_EMBED_DEVICE="cpu", RAG_EMBED_BACKEND="sentence-transformers", TOKENIZERS_PARALLELISM="false"); env.setdefault("HF_HOME", str(Path(os.environ.get("AMD_CI_WORK", str(home))) / "hf"))
        env.update(x.split("=", 1) for x in (a.head_env if a.state == "head" else a.base_env).split(",") if x)
        f = a.out.resolve().parent / f"day_{a.state}_{i}.json"; left = (a.limit_min - (time.time() - T0) / 60) / (n - i)
        cmd = [sys.executable, __file__, "--child", "1", "--out", str(f), "--models", m, "--limit-min", str(left)] + [x for k in ("arm", "state", "checkout", "ctx", "seeds", "cases", "turns", "reads", "lines", "think") for x in ("--" + k, str(getattr(a, k)))]
        p = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
        print("\n".join(x[:700] for x in p.stdout.splitlines() if x.startswith(("LOADED", "TREE", "BUDGET", "ROW", "ERR")))[-60000:], flush=True)
        if p.returncode: print(p.stdout[-3000:])
        logs.append(f"{m} {a.arm} {a.ctx} rc {p.returncode}"); rows += json.loads(f.read_text()) if f.exists() else []
    a.out.write_text(json.dumps(dict(state=a.state, ran=logs, rows=rows), indent=1)); sys.exit(0)
a.ctx = int(a.ctx); B = a.checkout.resolve() / "studio/backend"; os.chdir(B); sys.path.insert(0, str(B))
from huggingface_hub import hf_hub_download
from core.inference import tools as T_, llama_cpp as L_
from core.inference.llama_cpp import GgufLoadIntent
import routes.inference as R
from storage import studio_db
from auth.authentication import authenticated_via_api_key, get_current_subject
from fastapi import FastAPI
from fastapi.testclient import TestClient
repo, file = a.models.split(":"); path = hf_hub_download(repo, file); rows = []; b = R.get_llama_cpp_backend(); print("TREE", L_.__file__, "RATIO", L_._COMPACTION_HEADROOM_RATIO, flush=True)
ok = b.load_model(GgufLoadIntent(model_identifier=repo, gguf_path=path, n_ctx=a.ctx, disable_vision=True, n_parallel=1)); print("LOADED", ok, repo, b._effective_context_length, "gpu", getattr(b, "_gpu_offload_active", None), flush=True); assert ok
def page_sampling(repo, think=False):
    """What the chat page sends for this model: the model's own defaults, Qwen's table with thinking on."""
    from utils.inference import load_inference_config
    c = load_inference_config(repo); s = {k: c[k] for k in ("temperature", "top_p", "top_k", "min_p", "presence_penalty") if c.get(k) is not None}; s["repetition_penalty"] = c.get("repetition_penalty") or 1.0
    if think and "qwen3" in repo.lower(): s.update(temperature=0.6, top_p=0.95, top_k=20)
    print("SAMPLING", repo, s, flush=True); return s
SAMPLE = page_sampling(repo, bool(a.think))
told, chunks = [], b._iter_text_cancellable
def heard(*x, **k):
    tail, found = "", None
    try:
        for text in chunks(*x, **k):
            tail = (tail + (text if isinstance(text, str) else text.decode("utf-8", "replace")))[-6000:]; m = [re.findall(rf'"{n}":\s*([\d.]+)', tail) for n in ("cache_n", "prompt_n", "prompt_ms", "predicted_n")]
            if m[1]: found = [float((v or ["0"])[-1]) for v in m]
            yield text
    finally:
        if found: told.append(found)
b._iter_text_cancellable = heard
firsts, last, send = [], [""], b._stream_with_retry
def keep(client, url, payload, *x, **k): last[0] = json.dumps(payload.get("messages"), ensure_ascii=False); firsts.append(last[0]); return send(client, url, payload, *x, **k)
b._stream_with_retry = keep
app = FastAPI(); app.include_router(R.router, prefix="/v1"); app.dependency_overrides[get_current_subject] = lambda: "unsloth"; app.dependency_overrides[authenticated_via_api_key] = lambda: False; C = TestClient(app)
code = lambda k, s: f"Q{(k * 7919 + s * 131 + 1234) % 9000 + 1000}"
lines = a.lines or (32 if a.ctx > 16384 else 12)
def log(k, s): return "\n".join([f"2026-12-20 04:{i // 60:02}:{i % 60:02} job-{k} worker finished step {i * 7 + k} without errors" for i in range(lines)] + [f"ALERT disk {code(k, s)} is failing"])
class Chat:
    """The chat as the page keeps it: every request sends the whole of it."""
    def __init__(self, tid, saved, seed):
        self.tid, self.saved, self.seed, self.hist, self.n, self.cuts = tid, saved, seed, [], 0, []
        if saved: studio_db.upsert_chat_thread({"id": tid, "title": "t", "modelType": "base", "modelId": repo, "createdAt": 1})
        where = Path(T_._get_workdir(tid)) / "logs"; where.mkdir(parents=True, exist_ok=True)
        for k in range(1, 121): (where / f"{k}.log").write_text(log(k, seed))
    def row(self, role, parts, meta=None):
        self.n += 1
        if self.saved: studio_db.upsert_chat_message({"id": f"{self.tid}-{self.n}", "threadId": self.tid, "role": role, "content": parts, "createdAt": self.n + 1, "parentId": f"{self.tid}-{self.n - 1}" if self.n > 1 else None, **({"metadata": meta} if meta else {})})
    def ask(self, text):
        self.hist.append({"role": "user", "content": text}); self.row("user", [{"type": "text", "text": text}]); cut = 0
        body = dict(model=repo, stream=True, messages=[{"role": "system", "content": "You are a careful assistant. Answer briefly."}, *copy.deepcopy(self.hist)], thread_id=self.tid, session_id=self.tid, permission_mode="full", bypass_permissions=True, sandbox_level="low", background_tool_calls=False, context_overflow="truncate_oldest", enable_thinking=bool(a.think), enable_tools=True, enabled_tools=["terminal"], **SAMPLE, max_tool_calls_per_message=200)
        out, cur, trunc, calls, args = [], "", {}, {}, {}
        with C.stream("POST", "/v1/chat/completions", json=body, headers={"X-Unsloth-Events": "1"}) as r:
            if r.status_code != 200: print("ERR", r.status_code, r.read().decode()[:300], flush=True); return ""
            for line in r.iter_lines():
                if not line.startswith("data: ") or line == "data: [DONE]": continue
                e = json.loads(line[6:])
                if e.get("error"): print("ERR", str(e["error"])[:300], flush=True)
                if e.get("context_truncated"): trunc.update(e["context_truncated"]); cut += 1
                if e.get("type") == "tool_start": args[e["tool_call_id"]] = e.get("arguments") or args.get(e["tool_call_id"]) or {}
                elif e.get("type") == "tool_end":
                    i = e["tool_call_id"]; calls[i] = m = {"role": "tool", "tool_call_id": i, "name": e["tool_name"], "content": str(e.get("result") or "") or "(no output)"}
                    out += [{"role": "assistant", "content": cur.strip() or None, "tool_calls": [{"id": i, "type": "function", "function": {"name": e["tool_name"], "arguments": json.dumps(args.get(i, {}))}}]}, m]; cur = ""
                elif e.get("type") == "tool_model_note" and e["tool_call_id"] in calls: calls[e["tool_call_id"]]["extra_content"] = {"tool_model_suffix": e["suffix"]}
                for c in e.get("choices") or []: cur += (c.get("delta") or {}).get("content") or ""
        if cur.strip(): out.append({"role": "assistant", "content": cur.strip()})
        self.hist += out; parts = []
        for m in out:
            if m["role"] == "assistant" and m.get("content"): parts.append({"type": "text", "text": m["content"]})
            for c in m.get("tool_calls") or []: parts.append({"type": "tool-call", "toolCallId": c["id"], "toolName": c["function"]["name"], "args": json.loads(c["function"]["arguments"]), "argsText": c["function"]["arguments"], "result": calls[c["id"]]["content"]})
        self.row("assistant", parts, {"contextTruncation": trunc} if trunc else {"status": "ok"}); self.cuts.append(cut); return cur.strip()
def chat_case(c, seed):
    """Each turn reads a log or tells a fact; every fourth asks for one: the fact of 2 turns ago, or of one long ago."""
    towns = ["Arlow", "Benwick", "Corrin", "Dunmere", "Eastvale", "Farrow", "Glenholt", "Harwick", "Ivydale", "Jarrow", "Kelso", "Larkhill", "Marsden", "Norwell", "Oakham", "Penrith", "Quarley", "Ripon", "Selby", "Thirsk", "Ulverton", "Venford", "Wexham", "Yarm"]
    facts, got = [], []; turns = a.turns or (48 if a.ctx > 16384 else 36); k = 0
    for t in range(turns):
        if t % 4 == 3:
            far = (t // 4) % 2 == 1; what, want = facts[len(facts) // 4] if far else facts[-2]
            had = sum(c.cuts) > 0; firsts.clear(); h = len(c.hist); said = c.ask(what); used = [[x['function']['name'], x['function']['arguments'][:200]] for m in c.hist[h:] for x in m.get('tool_calls') or []]; one = firsts[0] if firsts else ''; got.append(dict(turn=t, far=far, back=len(facts) - (len(facts) // 4 if far else len(facts) - 2), right=want.lower() in said.lower(), cut_before=had, want=want, said=said[:200], held=want in last[0], held_first=want in one, calls=used, first_tail=one[-1500:] if had else ''))
            h = len(c.hist); twice = c.ask("Say it once more: only that, nothing else."); got[-1].update(calls_twice=[x['function']['name'] for m in c.hist[h:] for x in m.get('tool_calls') or []], again=want.lower() in twice.lower(), twice=twice[:200], held_twice=want in last[0], tail_twice=last[0][-1500:])   # a second question on the same old fact
        elif t % 2 == 0:
            k += 1; c.ask(f"Read the log with the command: cat logs/{k}.log . Then tell me in one sentence which disk is failing."); facts.append((f"Which disk was failing in the log {k} that we read? Only the disk's name.", code(k, seed)))
        else:
            town = towns[len(facts) // 2 % len(towns)]; v = str((t * 7919 + seed * 577) % 900 + 100); c.ask(f"Note for later: our shop in {town} has {v} chairs. Just say noted."); facts.append((f"How many chairs does our shop in {town} have? Only the number.", v))
    return got
def run_case(c, seed):
    n = a.reads or (45 if a.ctx > 16384 else 24)
    said = c.ask(f"Read the logs 1 to {n} one after the other, one command per log: cat logs/1.log , then cat logs/2.log and so on. Every log names one failing disk. When you have read all {n}, list all {n} failing disks, one line per log.")
    return [dict(turn=k, far=k <= n // 2, back=n - k, right=code(k, seed) in said, cut_before=True) for k in range(1, n + 1)]
for case in a.cases.split(","):
    for seed in range(1, a.seeds + 1):
        if time.time() - T0 > a.limit_min * 60: print("BUDGET at", case, seed); break
        told.clear(); c = Chat(f"day-{case}-{seed}-{a.think}", case.startswith("saved"), seed); t0 = time.time(); got = (chat_case if case.endswith("chat") else run_case)(c, seed)
        near, far = [g for g in got if not g["far"]], [g for g in got if g["far"]]
        rows.append(dict(arm=a.arm, detail=got, told=[list(map(int, x)) for x in told], cuts=list(c.cuts), again=sum(bool(g.get("again")) for g in got), again_far=sum(bool(g.get("again")) for g in got if g["far"]), model=repo, ctx=b._effective_context_length, case=case, seed=seed, think=a.think, right=sum(g["right"] for g in got), of=len(got), near=sum(g["right"] for g in near), near_of=len(near), far=sum(g["right"] for g in far), far_of=len(far), after_cut=sum(g["right"] for g in got if g["cut_before"]), after_cut_of=sum(g["cut_before"] for g in got), turns_cut=sum(x > 0 for x in c.cuts), calls=sum(m["role"] == "tool" for m in c.hist), rounds=len(told), read=sum(t[1] for t in told), cached=sum(t[0] for t in told), read_s=round(sum(t[2] for t in told) / 1000, 1), big_reads=sum(t[1] > a.ctx / 8 for t in told), secs=round(time.time() - t0, 1), served=[b._effective_context_length], reads=[int(t[1]) for t in told], got=got)); print("ROW", json.dumps(rows[-1])[:650], flush=True); a.out.write_text(json.dumps(rows))
b.unload_model(); os._exit(0)
