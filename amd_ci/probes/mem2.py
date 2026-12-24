"""micro.py TREE OUT [profile]: CPU seconds of single parts (no model, token count = characters / 3.2), with a hash of what they return."""
import sys, time, json, random, hashlib, os, statistics as S
tree, out = sys.argv[1], sys.argv[2]; prof = sys.argv[3] if len(sys.argv) > 3 else ""
sys.path.insert(0, tree + "/studio/backend")
R = random.Random(1); V = ["".join(R.choice("bcdfglmnprstv") + R.choice("aeiou") for _ in range(R.randint(1, 4))) for _ in range(6000)]; N = [w.capitalize() for w in V[:900]]
def page(i, chars, alike=False):
    r = random.Random(i); o = [f"# Report {i} of the regional archive\n"]; n = len(o[0]); s = 0
    while n < chars:
        s += 1
        p = f"## {s}. {r.choice(N)} {r.choice(N)} District\nWinner: {r.choice(N)} {r.choice(N)}\nBudget: {r.randint(1000, 99999)}\n" + " ".join(r.choice(V) for _ in range(r.randint(15, 60))).capitalize() + ". " + " ".join(r.choice(V) for _ in range(r.randint(8, 40))).capitalize() + ".\n"
        o.append(p); n += len(p) + 1
    return "\n".join(o)[:chars]
def log(i, chars):
    r = random.Random(10**6 + i); l = []; n = 0
    while n < chars: x = f"2026-01-{r.randint(1,28):02d} worker {r.randint(1,9)} step {len(l)} loss {r.random():.4f} {r.choice(V)}"; l.append(x); n += len(x) + 1
    return "\n".join(l)
Q = "Go through the reports of the regional archive one by one. For each district named " + ", ".join(N[k] for k in range(40, 52)) + " tell me the winner and the budget. Then compare the two largest budgets and write a short summary."
import core.inference.turn_record as T
from core.inference import cut_matches as C, nearest_text as NT
from core.inference import tool_call_parser as P
def turn(calls, chars):
    ms = [{"role": "user", "content": Q}]
    for i in range(calls):
        k = i % 4; name, args, body = (("web_search", {"query": f"report {i} archive"}, "Title: Report\nURL: https://example.org/r\nSnippet: " + page(i, min(chars, 1500))) if k == 0 else ("terminal", {"command": f"cat log{i}.txt"}, log(i, chars)) if k == 3 else ("web_search", {"url": f"https://example.org/report-{i}"}, page(i, chars) + f"\n\n... (page truncated: this is part of {4*chars} characters)"))
        ms += [{"role": "assistant", "content": f"Now report {i}.", "tool_calls": [{"id": f"c{i}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]}, {"role": "tool", "tool_call_id": f"c{i}", "content": body}]
    return ms
size = lambda ms: sum(int(len(str(m.get("content") or "")) / 3.2) + 8 + len(json.dumps(m.get("tool_calls") or "")) // 4 for m in ms)
CNT = [0]
def count(ms): CNT[0] += 1; return size(ms)
def notes(calls, chars, target, resets=1):
    ms = turn(calls, chars); shas = []
    rec = None; branch = []
    rec = T.TurnRecord(lambda: list(branch))
    CNT[0] = 0
    t0 = time.process_time()
    for k in range(resets):  # each reset sees one exchange more; first the preview, then the fit
        upto = len(ms) - 2 * (resets - 1 - k); branch[:] = ms[:upto]
        for r in (rec.preview(), rec):
            d = r.open(ms[:upto], None); kept = [ms[0], *ms[upto - 2 : upto]]; tok = size(kept); d.reserve(kept, target)
            res = d.attach(kept, list(kept), tok, room=T.room_for(target, tokens=tok, left=max(0, target - target // 16 - tok), free=max(0, target // 2 - tok)), most=T.room_for_every_call(target, tok), count_tokens=count, searchable=True)
            shas.append(json.dumps(res))
    return time.process_time() - t0, shas, CNT[0]
def timed(f):
    t0 = time.process_time(); r = f(); return time.process_time() - t0, r, 0

KEEP = []
def warm(calls, chars, target, tail=3):
    """A request that goes on: every result is read once at an earlier reset, then the time of the last ones."""
    ms = turn(calls, chars); branch = []; rec = T.TurnRecord(lambda: list(branch)); KEEP[:] = [rec]; ts = []; shas = []
    for upto in range(len(ms) - 2 * tail, len(ms) + 1, 2):
        branch[:] = ms[:upto]
        for r in (rec.preview(), rec):
            t0 = time.process_time(); d = r.open(ms[:upto], None); kept = [ms[0], *ms[upto - 2 : upto]]; tok = size(kept); d.reserve(kept, target)
            res = d.attach(kept, list(kept), tok, room=T.room_for(target, tokens=tok, left=max(0, target - target // 16 - tok), free=max(0, target // 2 - tok)), most=T.room_for_every_call(target, tok), count_tokens=count, searchable=True)
            ts.append(time.process_time() - t0); shas.append(json.dumps(res))
    return ts, hashlib.sha256("".join(shas).encode()).hexdigest()[:10]

import signal, collections
L = collections.Counter(); C2 = collections.Counter(); tot = [0]; LIVE = [0]
def tick(sig, f):
    if not LIVE[0]: return
    tot[0] += 1; L[f"{f.f_lineno} {f.f_code.co_name}"] += 1; seen = set()
    while f:
        k = f.f_code.co_name + ":" + str(f.f_lineno) if f.f_code.co_name in ("attach", "compose_with", "_ranked", "_standing_out", "_units", "reserve", "open") else f.f_code.co_name
        if k not in seen: seen.add(k); C2[k] += 1
        f = f.f_back
if os.environ.get("PROF"):  # only the later ones
    a, b_, c_ = map(int, os.environ["PROF"].split(","))
    notes(3, 3000, 6000); signal.signal(signal.SIGPROF, tick); ot = T.TurnRecord.open; n = [0]
    def op(self, *x): n[0] += 1; LIVE[0] = n[0] > 1; return ot(self, *x)
    T.TurnRecord.open = op; signal.setitimer(signal.ITIMER_PROF, 0.002, 0.002); print(warm(a, b_, c_)); signal.setitimer(signal.ITIMER_PROF, 0)
    [print(f"{100*k/tot[0]:5.1f}% {x}") for x, k in L.most_common(14)]; print("--"); [print(f"{100*k/tot[0]:5.1f}% {x}") for x, k in C2.most_common(34)]; sys.exit()

import tracemalloc, gc
notes(3, 3000, 6000)
def one(c, limit):
    if limit: T._PASSAGES = limit
    ts, sha = warm(*c, 4); KEEP.clear(); gc.collect()
    tracemalloc.start(); warm(*c, 1); gc.collect(); held = tracemalloc.get_traced_memory()[0]; rec = KEEP[0]
    info = {f.__name__.strip("_"): g.cache_info().currsize for f, g in rec.once.items()} if hasattr(rec, "once") else {}
    [g.cache_clear() for g in getattr(rec, "once", {}).values()]; gc.collect(); mb = (held - tracemalloc.get_traced_memory()[0]) / 1e6; tracemalloc.stop(); KEEP.clear()
    print(f"{os.path.basename(tree)} {c[0]}x{c[1]} limit {limit}: later {1000*S.median(ts[1:]):.0f} ms ({1000*min(ts[1:]):.0f}-{1000*max(ts[1:]):.0f}), remembered {mb:.1f} MB {info} {sha}", flush=True)
for c in ((50, 6000, 6000), (200, 6000, 6000), (200, 60000, 96000)):
    for l in (map(int, os.environ["LIM"].split(",")) if hasattr(T, "_PASSAGES") else (0,)): one(c, l)
