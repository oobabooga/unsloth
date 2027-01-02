import json
TITLE = "Idle Studio server memory on Windows"
MODE = "differential"
NEEDS = ["windows", "rocm", "gpu", "nvidia"]
def gates(obs):
    return [(f"{n} measured", bool(v.get("rss_rest")) and v.get("dist") is True, str(v.get("error")))
            for n, v in obs.items() if not n.startswith("_")]
def table(obs):
    return "```\n" + json.dumps({n: v for n, v in obs.items() if not n.startswith("_")}, indent=1, default=str)[:9000] + "\n```"
def base_shows_defect(b): return b["rss_rest"] > 400 and not b["idle_lines"]
def head_is_fixed(h): return h["rss_rest"] < 200 and bool(h["idle_lines"]) and h.get("pytest_rc") == 0 and not h["errors"]
