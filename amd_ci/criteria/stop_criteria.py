"""Criteria for probes/stop_probe.py: a compare reply stopped while it reads a long prompt must not hold up the next message,
and stops, regenerate and two chats at once must leave every other reply whole."""

TITLE = "Studio, transformers 7B: stop during a long prompt, regenerate, two chats at once"
MODE = "differential"
NEEDS = ["rocm", "gpu", "windows", "nvidia", "multi_gpu"]
WAIT = ("compare_stopped_behind_running_0", "compare_stopped_behind_running_1")


def _states(obs):
    return {k: v for k, v in obs.items() if not k.startswith("_")}


def _first(o, step, who="next"):
    return ((o.get("steps") or {}).get(step, {}).get(who) or {}).get("first_text_s")


def _prefill(o):
    return _first(o, "long_ref", "reply") or 0


def gates(obs):
    out = []
    for name, o in _states(obs).items():
        out.append((f"{name}: ran to the end", o.get("_probe_rc") == 0 and "fatal" not in o, str(o.get("fatal"))))
        got = _prefill(o)
        out.append((f"{name}: the long prompt takes over 14 s to read", got > 14, f"{got} s"))
        bad = [s for s, v in (o.get("steps") or {}).items() for w in v.values() if isinstance(w, dict) and w.get("error")]
        out.append((f"{name}: no reply errored", not bad, str(bad)))
    return out


def table(obs):
    states = _states(obs)
    rows = ["| step | " + " | ".join(states) + " |", "|---|" + "---|" * len(states)]
    for step in (states.get("head") or {}).get("steps") or {}:
        cells = []
        for o in states.values():
            v = (o.get("steps") or {}).get(step)
            cells.append("-" if v is None else "; ".join(
                f"{k}: first text {w['first_text_s']} s, end {w['end_s']} s, {w['deltas']} deltas, {w['finish']}"
                if isinstance(w, dict) and "first_text_s" in w else f"{k}={w}" for k, w in v.items()))
        rows.append(f"| {step} | " + " | ".join(cells) + " |")
    return "\n".join(rows)


def _late(o, step):
    """Seconds the next message waited beyond the reading of the stopped prompt."""
    got = _first(o, step)
    return None if got is None else got - _prefill(o)


def base_shows_defect(base):
    return all((_late(base, s) or 0) > 15 for s in WAIT)


def _wrong(head):
    steps, bad = head.get("steps") or {}, []
    for s in WAIT:
        late = _late(head, s)
        if late is None or late > 8:
            bad.append(f"{s}: next message {late} s late")
    flags = {"stop_mid_reply": "next_same", "compare_stopped_behind_running_0": "next_same",
             "compare_stopped_behind_running_1": "next_same", "stop_in_prompt_button": "next_same", "stop_in_prompt_direct": "next_same",
             "stop_in_prompt_drop": "next_same", "stop_in_prompt_direct_2": "next_same",
             "regenerate_after_stop_in_prompt": "same", "two_stopped_then_third": "third_same", "two_chats": "same",
             "compare_two": "same", "two_chats_stop_running": "other_whole", "two_chats_stop_waiting": "other_whole",
             "compare_two_chats_stop_running": "other_whole", "compare_two_chats_stop_waiting": "other_whole"}
    for step, flag in flags.items():
        if step in steps:
            got = steps[step].get(flag)
            if not (all(got) if isinstance(got, list) else got):
                bad.append(f"{step}: {flag}={got}")
    return bad


def head_is_fixed(head):
    bad = _wrong(head)
    missing = [s for s in ("two_chats_stop_waiting", "compare_two_chats_stop_waiting", "unload_after_stop")
               if s not in (head.get("steps") or {})]
    return not bad and not missing, "; ".join(bad + [f"missing {m}" for m in missing]) or "every check held"


def state_is_fixed(name, obs):
    bad = _wrong(obs)
    return not bad, "; ".join(bad) or "stops in a long prompt held"
