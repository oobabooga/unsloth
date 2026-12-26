"""Criteria: a 57,000-file trusted folder can be saved and run from, inside the OS sandbox."""
from __future__ import annotations

TITLE = "A trusted folder of 57,000 files in the Windows sandbox"
MODE = "differential"
NEEDS: list[str] = []


def _call(o, name):
    return (o.get(f"call_{name}") or {})


def gates(obs):
    out = []
    for n in ("base", "head"):
        o = obs.get(n) or {}
        out.append((f"{n}: OS sandbox works", bool(o.get("sandbox_available")), str(o.get("capability"))[:300] + str(o.get("mxc"))[:600]))
        out.append((f"{n}: a plain call works", "hi" in str(_call(o, "no_folder").get("out")), str(_call(o, "no_folder"))[:300]))
    return out


def table(obs):
    keys = ["save_large", "call_no_folder", "call_run_1", "call_run_2", "call_run_3", "call_write", "save_nested_env", "call_read_env"]
    rows = ["| step | base | head |", "|---|---|---|"]
    for k in keys:
        cells = [str((obs.get(n) or {}).get(k))[-420:].replace("|", "/").replace("\n", " ") for n in ("base", "head")]
        rows.append(f"| {k} | {cells[0]} | {cells[1]} |")
    return "\n".join(rows)


def base_shows_defect(o):
    return (o.get("save_large") or {}).get("result") != "saved"


def head_is_fixed(o):
    return (
        (o.get("save_large") or {}).get("result") == "saved"
        and all("RAN-FROM-TRUSTED" in str(_call(o, f"run_{n}").get("out")) and not _call(o, f"run_{n}").get("asks") for n in (1, 2, 3))
        and not o.get("planted_exists")
        and ".env" in str((o.get("save_nested_env") or {}).get("result"))
        and "SECRET-VALUE" not in str(_call(o, "read_env").get("out"))
    )
