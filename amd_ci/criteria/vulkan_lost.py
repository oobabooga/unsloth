"""Criteria: a lost Vulkan GPU must not leave Studio with a model that looks loaded and fails every message."""
TITLE = "Studio with a lost Vulkan GPU, shipped Windows llama-server"
MODE = "differential"
NEEDS = ["windows", "gpu", "nvidia", "multi_gpu"]
KEYS = ["control@b13729", "startup@b13729", "typed@b13729", "midchat@b13729", "startup@b12966"]


def _s(o, k):
    return o.get(k) or {}


def _ok(v):
    return str(v or "").startswith("OK ")


def gates(obs):
    states = {n: v for n, v in obs.items() if not n.startswith("_")}
    out = [("every scenario reported", all("spawn_ctx" in _s(v, k) for v in states.values() for k in KEYS), "")]
    out.append(("no loss: model loads once and answers", all(_ok(_s(v, KEYS[0]).get("chat1")) and len(_s(v, KEYS[0]).get("spawn_ctx") or []) == 1 for v in states.values()), ""))
    out.append(("loss was injected", all(_s(v, k).get("injected") for v in states.values() for k in KEYS[1:]) and not any(_s(v, KEYS[0]).get("injected") for v in states.values()), ""))
    out.append(("runs on the Radeon", all("Radeon" in str(_s(v, KEYS[0]).get("device")) for v in states.values()), str([_s(v, KEYS[0]).get("device") for v in states.values()])[:200]))
    out.append(("old build recovers from a warmup loss", all(_ok(_s(v, KEYS[4]).get("chat1")) for v in states.values()), ""))
    return out


def table(obs):
    rows = ["| state | scenario | loaded | launches (-c) | exit codes | chat | after loss |", "|---|---|---|---|---|---|---|"]
    for n, v in obs.items():
        if n.startswith("_"):
            continue
        for k in KEYS:
            s = _s(v, k)
            rows.append(f"| {n} | {k} | {s.get('loaded', str(s.get('load_error') or s.get('crashed'))[:110])} | {s.get('spawn_ctx')} | {s.get('exit_codes')} | {str(s.get('chat1'))[:50]} | {str(s.get('chat_on_loss'))[:40]} -> {str(s.get('chat_after'))[:40]} |".replace("\n", " "))
    return "\n".join(rows)


def base_shows_defect(b):
    s, m = _s(b, KEYS[1]), _s(b, KEYS[3])
    return bool(s.get("loaded")) and "Compute error" in str(s.get("chat1")) and "Compute error" in str(m.get("chat_after"))


def head_is_fixed(h):
    s, t, m = _s(h, KEYS[1]), _s(h, KEYS[2]), _s(h, KEYS[3])
    return bool(s.get("loaded")) and _ok(s.get("chat1")) and s.get("effective_ctx") == 248064 and _ok(m.get("chat_after")) and not t.get("loaded")
