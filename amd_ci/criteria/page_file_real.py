#!/usr/bin/env python3
"""On a real Windows 11: saved chats beside a full commit stay within one chat, and the page file is read."""
import json

TITLE = "Saved chats against the real page file"
MODE = "differential"
NEEDS = ["windows", "nvidia"]


def gates(obs):
    states = {k: v for k, v in obs.items() if not k.startswith("_")}
    return [
        ("every state ran", all("error" not in v for v in states.values()), str({k: v.get("error") for k, v in states.items()})),
        ("commit was read", all(v.get("headroom_mib") for v in states.values()), ""),
    ]


def table(obs):
    return "\n".join(f"### {k}\n```json\n{json.dumps(v, indent = 1)}\n```" for k, v in obs.items() if not k.startswith("_"))


def base_shows_defect(base):
    return base["cache_ram"]["tight"][0] == 8192


def head_is_fixed(head):
    p = head.get("pagefile")
    return bool(p) and not p["partly_unread"] and head["cache_ram"]["tight"][0] <= 2048 and head["cache_ram"]["roomy"][0] == 8192
