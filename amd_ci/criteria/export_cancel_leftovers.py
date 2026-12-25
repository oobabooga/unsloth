"""A cancelled export must leave no temporary model copy; a finished one no owner marker."""
import json

TITLE = "Temporary model copies left by a cancelled export"
MODE = "differential"
NEEDS = ["gpu"]
KINDS = ("gguf", "torchao")


def _states(obs):
    return {k: v for k, v in obs.items() if not k.startswith("_")}


def gates(obs):
    return [(f"{n}: a GGUF export was really stopped mid save",
             bool((v.get("cancel_gguf") or {}).get("stopped")) and v["cancel_gguf"]["big_when_cancelled_mb"] >= 300,
             json.dumps(v.get("cancel_gguf"))[:200]) for n, v in _states(obs).items()]


def table(obs):
    rows = ["| state | step | result |", "|---|---|---|"]
    for n, v in _states(obs).items():
        for k in [f"cancel_{x}" for x in KINDS] + [f"full_{x}" for x in KINDS] + ["markers_at_end", "rc"]:
            rows.append(f"| {n} | {k} | {json.dumps(v.get(k))[:900].replace('|', '/')} |")
    return "\n".join(rows)


def base_shows_defect(base):
    return base["cancel_gguf"]["left_mb"] > 100


def head_is_fixed(head):
    return head["cancel_gguf"]["left_mb"] == 0 and (head.get("cancel_torchao") or {}).get("left_mb", 0) == 0 and not head.get("markers_at_end")
