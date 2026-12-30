"""Hotfix of v0.1.943 on Windows with an AMD GPU (unsloth issue 28094): a card that other programs fill must not refuse the load; the normal launch must work as before."""
TITLE = "Studio v0.1.943 hotfix: real launches on a Radeon 8060S under Windows, ROCm and Vulkan, llama.cpp b13729-mix-8561dd4"
MODE = "differential"
NEEDS = ["gpu", "windows", "discrete_gpu"]
KINDS = ("rocm", "vulkan")


def _run(s, name):
    return ((s.get("cases") or {}).get(name) or {}).get("run") or {}


def _works(r):
    return bool(r.get("load_s") and not r.get("failed") and not r.get("guard") and "paris" in (r.get("answer") or "").lower() and (r.get("prompt") or [0])[0] > 2000)


def gates(obs):
    states = {k: v for k, v in obs.items() if not k.startswith("_")}
    out = [("the normal launch loads in every state", all(_works(_run(s, k + " real")) for s in states.values() for k in KINDS), "")]
    out.append(("every state planned with its own tree", len({(s["cases"].get("vulkan real") or {}).get("studio") for s in states.values()}) == len(states), ""))
    out.append(("the layers are on the GPU", all((_run(s, k + " real").get("layers") or "0/1").split("/")[0] not in ("0",) for s in states.values() for k in KINDS), ""))
    return out


def base_shows_defect(s):
    bad = [k for k in KINDS if not _run(s, k + " filled").get("load_s")]
    return len(bad) == len(KINDS), "refused with a filled card: %s" % bad


def head_is_fixed(s):
    bad = [k + " " + c for k in KINDS for c in ("real", "filled") if not _works(_run(s, k + " " + c))]
    return not bad, "does not load or answer: %s" % bad


def state_is_fixed(name, s):
    return head_is_fixed(s)
