"""A real APU must keep its shared-memory answer on a Vulkan build."""
TITLE = "APU memory type on a Vulkan build, base versus head"
MODE = "regression"
NEEDS = ["rocm"]


def gates(obs):
    out = []
    for n in ("base", "head"):
        o = obs.get(n) or {}
        ok = bool(o.get("vulkan_build") and o.get("rocm_apus") and o.get("vulkan_rows"))
        out.append((f"{n}: Vulkan build, ROCm APU and Vulkan rows seen", ok, str(o)[:900]))
    return out


def table(obs):
    return "\n".join(["| state | rocm apus | vulkan rows | wants |", "|---|---|---|---|"] + [
        f"| {n} | {o.get('rocm_apus')} | {o.get('vulkan_rows')} | {o.get('wants')} |" for n, o in obs.items() if o])


def head_is_worse(base, head):
    worse = base.get("wants") != head.get("wants")
    return worse, f"base {base.get('wants')} head {head.get('wants')}"
