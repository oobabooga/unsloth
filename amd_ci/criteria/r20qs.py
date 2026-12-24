TITLE = "LoRA layers beside packed GGUF layers, streamed from RAM against resident"
MODE = "regression"
NEEDS = ["gpu", "rocm"]


def gates(obs):
    c = (obs.get("head") or {}).get("cells") or []; return [("six cells", len(c) == 6 and all("equal" in x and x.get("applied", True) for x in c), str((obs.get("head") or {}).get("error"))[-300:])]


def head_is_worse(base, head):
    bad = [x for x in head.get("cells") or [] if not (x.get("equal") or x["how"] == "leaf" and x.get("max_diff", 9) < 0.5) or not x.get("lora_changes")]  # leaf: PEFT's own forward rounds the LoRA's part once more; return bool(bad), str(bad)[:400] or "equal"


def table(obs): return "| rank | how | equal | peak MB | all resident MB |\n|---|---|---|---|---|\n" + "\n".join(f"| {x['rank']} | {x['how']} | {x.get('equal')} | {x.get('peak_mb')} | {x.get('resident_mb')} |" for x in (obs.get("head") or {}).get("cells") or [])
