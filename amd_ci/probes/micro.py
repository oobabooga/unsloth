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
CASES = {}
for calls, chars, target, resets in ((5, 6000, 6000, 3), (50, 6000, 6000, 10), (200, 6000, 6000, 10), (500, 6000, 6000, 10), (40, 30000, 24000, 10), (40, 120000, 120000, 3), (20, 2000000, 200000, 1)):
    CASES[f"notes {calls} calls x {chars} chars, target {target}, {resets} resets"] = lambda a=(calls, chars, target, resets): notes(*a)
for chars in (5000, 50000, 200000, 500000, 2000000):
    pg = page(3, chars)
    CASES[f"quotes page {chars}"] = lambda pg=pg: timed(lambda: C.told(pg, 4000, Q, 2000, lambda n: 4000 - n))
big = "Report. " + page(4, 2000000).replace("\n", " ").replace("#", "")
CASES["quotes one line 2000000"] = lambda: timed(lambda: C.told(big, 4000, Q, 2000, lambda n: 4000 - n))
code = "\n".join(f"    def f{k}(self, {V[k%6000]}, {V[(k*7)%6000]}): return self.{V[(k*3)%6000]}[{k}]" for k in range(12000))
CASES["quotes blank lines 60000"] = lambda: timed(lambda: C.told(page(3, 6000) + " " * 60000 + "x\n" + page(5, 6000), 4000, Q, 2000, lambda n: 4000 - n))
CASES[f"nearest place in {len(code)} chars"] = lambda: timed(lambda: list(NT.nearest_text(code, "\n".join(code.split("\n")[7000:7030]).replace("self", "selv", 3)) or []))
for nm, tx in {"prose": "I will now look at the next file and then I'll write the summary. " * 200, "a": "a" * 20000, "future": "in the future sessions keep that " * 600, "dots": "I'll do it... " * 1500, "quotes": "'" * 8000}.items():
    CASES[f"reminder check {nm} {len(tx)}"] = lambda tx=tx: timed(lambda: [P.is_short_intent_without_action(tx[:n]) for n in (300, 600, 1000, 1500, 1999, 20000)])
if prof:
    notes(3, 3000, 6000)
    import cProfile, pstats
    pr = cProfile.Profile(time.process_time); f = next(v for k, v in CASES.items() if k.startswith(prof)); pr.enable(); f(); pr.disable(); pstats.Stats(pr).sort_stats("tottime").print_stats(28); sys.exit()
notes(3, 3000, 6000)  # what is imported late
only = os.environ.get("ONLY", ""); reps = int(os.environ.get("REPS", "3"))
for name, f in CASES.items():
    if only and only not in name: continue
    ts = []; r = n = None
    for _ in range(reps): t, r, n = f(); ts.append(t)
    row = dict(tree=os.path.basename(tree), case=name, median=round(S.median(ts), 4), low=round(min(ts), 4), high=round(max(ts), 4), counts=n, sha=hashlib.sha256(json.dumps(r).encode()).hexdigest()[:12])
    print(f"{row['case']:62} {row['median']:9.4f}s ({row['low']:.4f}-{row['high']:.4f}) counts {n} {row['sha']}", flush=True); open(out, "a").write(json.dumps(row) + "\n")
