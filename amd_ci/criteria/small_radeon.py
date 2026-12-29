"""Base: a small Radeon PC without PyTorch is not recognised. Head: it is, quickly; other PCs are not."""
import json

TITLE = "Small Radeon PC without PyTorch is recognised"
MODE = "differential"
NEEDS = ["gpu", "windows"]


def _states(obs):
    return {k: v for k, v in obs.items() if not k.startswith("_")}


def gates(obs):
    s = _states(obs)
    return [
        ("probe ran", all("error" not in v for v in s.values()), str([v.get("error") for v in s.values()])[:1500]),
        ("no PyTorch", all(v.get("torch_absent") for v in s.values()), ""),
        ("real Radeon on Windows", all(v.get("platform") == "win32" and v.get("amd_rows") for v in s.values()), ""),
    ]


def table(obs):
    return "```\n" + json.dumps(_states(obs), indent=1) + "\n```"


def base_shows_defect(base):
    return base.get("first") is False


def head_is_fixed(head):
    return head.get("first") is True and head.get("encoder") == "Q4_K_M" and head.get("two_cards") is False
