#!/usr/bin/env python3
"""Criteria: at base a new strength is a full load; at head it is not, and every clip is a fresh load's clip."""

TITLE = "New LoRA strength on a loaded LTX-2.5 GGUF"
MODE = "differential"
NEEDS = ["gpu", "rocm", "nvidia", "multi_gpu"]


def _loads(o):
    return [r for r in o.get("rows", []) if r.get("step") == "load"]


def _states(obs):
    return {k: v for k, v in obs.items() if not k.startswith("_")}


def gates(obs):
    out = []
    for name, o in _states(obs).items():
        env = next((r for r in o.get("rows", []) if r.get("step") == "env"), {})
        out.append((f"{name}: a GPU ran it", bool(env.get("gpu")), str(env.get("gpu"))))
        clips = [r for r in o.get("rows", []) if r.get("step") == "clip" and r.get("frames")]
        out.append((f"{name}: two clips were made", len(clips) >= 2, str(len(clips))))
        first = (_loads(o) or [{}])[0]
        out.append((f"{name}: the LoRA is on the model", bool(first.get("layers")), str(first.get("layers"))))
    return out


def table(obs):
    rows = ["| state | load | in place | s | layers off / all | switchable | policy |", "|---|---|---|---|---|---|---|"]
    for name, o in _states(obs).items():
        for r in _loads(o):
            st = r.get("status") or {}
            rows.append(
                f"| {name} | {r['tag']} | {r['in_place']} | {r['s']} | {r.get('off')} / {r.get('layers')} | "
                f"{st.get('switchable_loras')} | {st.get('offload_policy')} {st.get('attention_backend')} |"
            )
        for r in o.get("rows", []):
            if r.get("step") == "difference":
                rows.append(f"| {name} | {r['a']} - {r['b']} | max {r['max']} mean {r['mean']} | | | | sound {r['sound']} |")
            if r.get("step") in ("compare", "factors"):
                rows.append(f"| {name} | {r.get('a', r.get('what'))} = {r.get('b', 'fresh')} | {r.get('identical', r.get('equal'))} | | | | {r.get('max', '')} |")
        rows.append(f"| {name} | failures | {o.get('fail')} | | | | |")
    return "\n".join(rows)


def _second(o):
    loads = _loads(o)
    return loads[1] if len(loads) > 1 else {}


def base_shows_defect(o):
    r = _second(o)
    return r.get("in_place") is False, f"a new strength took {r.get('s')} s, in place: {r.get('in_place')}"


def head_is_fixed(o):
    r = _second(o)
    ok = r.get("in_place") is True and not o.get("fail") and o.get("plan") == "beside"
    return ok, f"a new strength took {r.get('s')} s, in place: {r.get('in_place')}; failures: {o.get('fail')}"


def state_is_fixed(name, o):
    r = _second(o)
    return r.get("in_place") is True and not o.get("fail"), f"in place: {r.get('in_place')}, {o.get('fail')}"
