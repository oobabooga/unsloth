import sys, time, json, statistics as S; sys.path.insert(0, sys.argv[1] + "/studio/backend")
import core.inference.cut_calls as C, core.inference.cut_thought as T
def prog(n): return "\n".join(f"def part_{k}(a, b):\n    total = a * {k} + b\n    if total > {k}:\n        return total\n    return {k}\n\nVALUE_{k} = part_{k}(1, 2)\n" for k in range(n))
def flat(n): return "\n".join(f"VALUE_{k} = compute({k}, 'text {k}')" for k in range(n))
render = lambda m: "P<a>" + ((m["content"] + "<c>" + "".join(json.dumps(c["function"]) for c in m["tool_calls"]) + "</c>") if m else "")
for nm, tx in (("program 10K", prog(75)), ("program 100K", prog(750)), ("program 400K", prog(3000)), ("flat 100K", flat(2700)), ("flat 400K", flat(10800)), ("one line 100K", "x = 1; " * 14000), ("blank lines 100K", "a\n" + "\n" * 100000)):
    raw = json.dumps({"command": tx})[:-2]; call = {"id": "c", "function": {"name": "terminal", "arguments": raw}}
    for f, g in (("before_it_repeated", lambda: C.before_it_repeated(raw)), ("before_the_outline", lambda: C.before_the_outline(raw, 100)), ("open_call", lambda: C.open_call([call], "", render=render, limit=6000)), ("cut_turn", lambda: C.cut_turn([call], save=lambda t: ("p", True))), ("ended_where", lambda: C.ended_where_it_began_again(call, {}))):
        ts = []
        for _ in range(3):
            t = time.process_time(); g(); ts.append(time.process_time() - t)
        print(f"{nm:18} {len(raw):7} {f:20} {S.median(ts):8.4f} ({min(ts):.4f}-{max(ts):.4f})", flush=True)
