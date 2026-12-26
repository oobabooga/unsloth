"""Criteria: an AMD host that gets Vulkan after setup must move audio.cpp to the GPU build, and be told why it was on the CPU."""
TITLE = "audio.cpp on an AMD host that gets Vulkan later"
MODE = "differential"
NEEDS = ["gpu", "docker", "nvidia", "multi_gpu", "xpu", "mlx"]
RUNS = ("no_vulkan", "no_vulkan_again", "vulkan_installed", "vulkan_installed_again")

def _b(s, run): return s["runs"].get(run, {}).get("record", {}).get("backend")
def _note(s, run): return any("audio runs on the CPU" in x for x in s["runs"].get(run, {}).get("steps", []))

def gates(obs):
    out = []
    for n, s in obs.items():
        if n.startswith("_"): continue
        ok = all(_b(s, r) for r in RUNS)
        out.append((f"{n}: all four setup runs left a record", ok, str(s.get("rc")) + ("" if ok else " " + s["log"][-600:])))
        out.append((f"{n}: AMD detected, CPU build without Vulkan", _b(s, "no_vulkan") == "cpu" and s["runs"]["no_vulkan"]["record"]["detected_accelerator"] == "vulkan", ""))
    return out

def table(obs):
    rows = ["| state | run | setup prints | installed backend | installed at |", "|---|---|---|---|---|"]
    for n, s in obs.items():
        if n.startswith("_"): continue
        for r in RUNS:
            x = s["runs"].get(r, {})
            rows.append(f"| {n} | {r} | {'<br>'.join(x.get('steps', []))} | {_b(s, r)} | {x.get('record', {}).get('installed_at_utc')} |")
        rows.append(f"| {n} | devices | {s['devices'][:300].strip()!r} | | |")
        rows.append(f"| {n} | container without a GPU | {s['nogpu']['log'][-400:].strip()!r} | | |")
    return "\n".join(rows)

def base_shows_defect(s): return _b(s, "vulkan_installed") == "cpu" and not _note(s, "no_vulkan")

def head_is_fixed(s):
    r = s["runs"]
    return (_note(s, "no_vulkan") and _note(s, "no_vulkan_again")
            and r["no_vulkan"]["record"]["installed_at_utc"] == r["no_vulkan_again"]["record"]["installed_at_utc"]
            and _b(s, "vulkan_installed") == "vulkan" and not _note(s, "vulkan_installed")
            and r["vulkan_installed"]["record"]["installed_at_utc"] == r["vulkan_installed_again"]["record"]["installed_at_utc"]
            and "Vulkan:0" in s["devices"])
