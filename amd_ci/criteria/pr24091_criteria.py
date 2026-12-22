import statistics as st

TITLE = "Caller KV cache on transformers 5.27.1 and decode speed, base versus head"
MODE = "regression"
NEEDS = ["rocm", "gpu"]
FAST = "unsloth.models."


def rows(o):
    return {(m, k): v for m, r in ((o or {}).get("check") or {}).items() if isinstance(r, dict) for k, v in r.items()}


def bad(v):
    return isinstance(v, str) and "Error" in v


def perf(obs):
    p, out = (obs.get("head") or {}).get("perf") or {}, []
    for k in ("eager_b1", "eager_b4", "graph_b1", "graph_b4"):
        for f in ("decode_tok_s", "ttft_ms", "peak_mib", "replays"):
            b, h = ([r[k][f] for r in p.get(x, []) if k in r] for x in ("base", "head"))
            if b and h:
                mb, mh = st.median(b), st.median(h)
                out.append((k, f, mb, min(b), max(b), mh, min(h), max(h), mh / mb if mb else 0))
    return out


def gates(obs):
    out = []
    for n in ("base", "head"):
        o = obs.get(n) or {}
        r = rows(o)
        out.append((f"{n} ran the fast forward on the GPU", any(k[1].startswith("forward_in") and str(v).startswith(FAST) for k, v in r.items()),
                    str(o.get("error") or (o.get("check") or {}).get("FAILED", "ok"))[-900:]))
    pf = perf(obs)
    out.append(("both arms timed", len(pf) == 16, str([r.get("FAILED", "")[-500:] for x in ((obs.get("head") or {}).get("perf") or {}).values() for r in x if "FAILED" in r][:1])))
    out.append(("graph decode replayed in both arms", any(r[1] == "replays" for r in pf) and all(r[2] > 0 and r[5] > 0 for r in pf if r[1] == "replays" and r[0].startswith("graph")), "replays"))
    return out


def table(obs):
    b, h = rows(obs.get("base")), rows(obs.get("head"))
    L = ["| model | check | base | head |", "|---|---|---|---|"]
    L += [f"| {k[0][:30]} | {k[1]} | {str(b.get(k))[:110]} | {str(v)[:110]} |" for k, v in h.items() if b.get(k) != v]
    L += ["", f"{sum(b.get(k) == v for k, v in h.items())} of {len(h)} checks identical", "",
          "| mode | metric | base median [min, max] | head median [min, max] | head/base |", "|---|---|---|---|---|"]
    L += [f"| {r[0]} | {r[1]} | {r[2]:.2f} [{r[3]:.2f}, {r[4]:.2f}] | {r[5]:.2f} [{r[6]:.2f}, {r[7]:.2f}] | {r[8]:.4f} |" for r in perf(obs)]
    p = (obs.get("head") or {}).get("perf") or {}
    L += ["", "forward overhead, stub decoder (us/call): " + str({x: [round(r.get("stub_us", -1), 2) for r in v] for x, v in p.items()}),
          "tokens equal: " + str({k: len({r[k]["tok"] for v in p.values() for r in v if k in r}) == 1 for k in ("eager_b1", "eager_b4", "graph_b1", "graph_b4")})]
    return "\n".join(L)


def head_is_worse(base, head):
    b, h = rows(base), rows(head)
    new = [k for k, v in h.items() if bad(v) and not bad(b.get(k))]
    slow = [r for r in perf({"head": head}) if r[1] == "decode_tok_s" and r[8] < 0.95 and r[7] < r[3]]
    return bool(new or slow), f"new errors {new}; slower decode {[(r[0], round(r[8], 3)) for r in slow]}"
