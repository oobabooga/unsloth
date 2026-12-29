"""Criteria: every picture of probes/ref_tile_probe.py was made. The comparison of the pictures happens elsewhere."""
TITLE = "Edits with a reference photo: VAE tile of the load, strips, no tiles (Vulkan engine)"
MODE = "regression"
NEEDS = ["gpu", "linux"]


def _sh(obs):
    for name in ("base", "head"):
        s = (obs.get(name) or {}).get("shared")
        if s:
            return s
    return {}


def gates(obs):
    s = _sh(obs)
    runs = s.get("runs") or {}
    return [("engine bundle matches the release", bool(s.get("sha_ok")), str(s.get("error"))),
            ("Vulkan card listed", bool(s.get("gpu_listed")), ""),
            ("22 pictures made", len(runs) == 22 and all(r.get("rc") == 0 and r.get("sha256") for r in runs.values()),
             f"{len(runs)}: " + ", ".join(k for k, r in runs.items() if r.get("rc") != 0))]


def table(obs):
    rows = ["| picture | sampling s | decode s | total s | sha256 |", "|---|---|---|---|---|"]
    for k, r in (_sh(obs).get("runs") or {}).items():
        rows.append(f"| {k} | {r.get('sampling_s')} | {r.get('decode_s')} | {r.get('generate_s')} | {str(r.get('sha256'))[:12]} |")
    return "\n".join(rows)


def head_is_worse(base, head):
    return False, "one engine, no comparison between the states"
