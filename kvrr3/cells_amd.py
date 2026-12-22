"""Arms of the gfx1151 timing. Main pair: ONE build (r14.2 plus all --kv-resident-seqs pins), Studio's own launch with parking on (its default there) against
the same launch with UNSLOTH_LLAMA_SERVER_PREEMPT=0, on a plan with two or more slots. capture(tag, bin, *args) -> (argv, env) or None."""
import collections, json, os
OFF, R1 = ("--env", "UNSLOTH_LLAMA_SERVER_PREEMPT=0"), ("--env", "UNSLOTH_KV_RESIDENT_SEQS=1")
opt = lambda a, f, d=None: a[a.index(f) + 1] if f in a else d  # noqa: E731
slots = lambda x: int(opt(x[0], "--parallel", 1))  # noqa: E731
parks = lambda x: int(opt(x[0], "--preempt-ram", 0)) != 0  # noqa: E731


def setf(a, f, v):
    a = list(a); a[a.index(f) + 1] = str(v); return a


def make(M, capture, log):
    out = []
    for be in ("hip", "vk"):
        # Studio's default first; only when that plan has one slot, a plan the user would have to ask for (named in the log and in the cell)
        for how in ((), ("--parallel", "4"), ("--parallel", "4", "--ctx", "65536"), ("--parallel", "2", "--ctx", "32768")):
            t = "" if not how else "_" + "".join(x.strip("-") for x in how)
            D, F = capture("D_" + be + t, "f4" + be, *how), capture("F0_" + be + t, "f4" + be, *(how + OFF))
            if D and F and slots(D) >= 2 and parks(D) and not parks(F):
                break
            log("no parking pair on", be, "with", how or "Studio's default", "slots", D and slots(D), "parks", D and parks(D))
        else:
            raise SystemExit("no plan with two or more slots that parks on " + be)
        B, S1, D1 = capture("B_" + be + t, "r142" + be, *how), capture("A_" + be + t, "r142" + be, *(how + ("--parallel", "1"))), capture("D1_" + be + t, "f4" + be, *(how + R1))
        if not B or parks(B):
            raise SystemExit("today's launch on %s is missing or parks: %s" % (be, B))
        A = ([x for x in setf(B[0], "--parallel", 1) if x != "--kv-unified"], {k: v for k, v in B[1].items() if k != "LLAMA_KV_ROWS_DISABLE"})  # today's line with one slot, same context
        ctx = {n: opt(x[0], "-c") for n, x in (("D", D), ("F0", F), ("B", B), ("one slot", S1), ("D1", D1)) if x}
        a, b = list(D[0]), list(F[0])
        for f in ("--preempt-ram", "--kv-resident-seqs"):
            if f in a:
                i = a.index(f); del a[i:i + 2]
        log("CELL", be, "plan", how or "Studio's default", "slots", slots(D), "contexts", ctx, "| on and off differ only by the parking flags:", a == b, "| env on", D[1], "off", F[1])
        deep = ["deep"] if M == "g26" else []; one = ["d0", "pp8k", "c16"]; mu = ["mu2", "mu4"]
        arm = lambda n, bn, x, tests, **e: {"name": n, "bin": bn + be, "argv": x[0], "env": dict(x[1], **e), "tests": tests}  # noqa: E731
        arms = [arm("F0", "f4", F, one + deep + mu), arm("F0b", "f4", F, one + deep), arm("D", "f4", D, one + deep + mu), arm("B", "r142", B, one + mu), arm("A", "r142", A, one + deep), arm("Arel", "rel", A, one)]
        orders = [["F0", "D", "F0b", "A", "B", "Arel"], ["D", "F0b", "F0", "B", "A"], ["F0b", "F0", "D", "A", "B"]]
        if D1 and D1[0] != D[0] and slots(D1) >= 2:
            arms.append(arm("D1", "f4", D1, one + mu)); orders[1].append("D1"); orders[2].append("D1")
        base = {"model": M, "free_mib": 0, "gen": 128 if M == "g26" else 96, "deep": 60000, "plan": list(how), "contexts": ctx}
        out.append(dict(base, name="aa_%s_%s" % (M, be), rounds=1, tests=one, arms=[arm("F0", "f4", F, one), arm("F0b", "f4", F, one)], orders=[["F0", "F0b"]]))
        out.append(dict(base, name="tr_%s_%s" % (M, be), rounds=1, tests=["d0", "c16"], arms=[arm("Dt", "f4", D, ["d0", "c16"], LLAMA_KVU_FAST_TRACE="1")], orders=[["Dt"]]))  # not timed: which path ran; before the long cell, which may use up the time
        out.append(dict(base, name="%s_%s" % (M, be), rounds=3, deep_rounds=2, tests=one, arms=arms, orders=orders))
    return out


def check(d, M, log):
    """what must hold for a result to count; returns the list of problems"""
    bad = []
    for be in ("hip", "vk"):
        p = os.path.join(d, "%s_%s" % (M, be), "result.jsonl"); rows = [json.loads(l) for l in open(p)] if os.path.exists(p) else []
        n = collections.Counter(r["arm"] for r in rows if r["kind"] == "end"); log("complete runs", be, dict(n))
        bad += ["%s: %s ran %d times" % (be, a, n[a]) for a in ("F0", "F0b", "D") if n[a] < 2]
        on = {r["arm"]: bool((r.get("preempt") or {}).get("enabled") if isinstance(r.get("preempt"), dict) else r.get("preempt")) for r in rows if r["kind"] == "launch"}
        log("server reports parking", be, on)
        bad += ["%s: parking is %s in %s" % (be, on.get(a), a) for a, w in (("D", True), ("F0", False), ("F0b", False), ("B", False)) if a in on and on[a] != w]
        bad += ["%s %s: %s" % (be, r["arm"], r.get("err", "")[:200]) for r in rows if r.get("err")][:5]
    return bad
