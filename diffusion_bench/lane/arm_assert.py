"""arm_assert.py STATES_JSON STATES_AA_JSON --base-sha SHA --marker REL::NEEDLE ...  (AMD lane 2, Dec 17)

Before any GPU work: print, per state, the checkout path, its git HEAD, the patch the head carries and how many times
each head-only marker string occurs in each tree; exit 1 unless
  - the base checkout's HEAD is --base-sha (origin/main) and it carries none of the markers,
  - the head checkout carries every marker,
  - the A/A states file points both of its states at the base checkout.
Writes the same facts to OUT (arm_assert.json beside the states file)."""
import argparse
import json
import subprocess
import sys
from pathlib import Path


def git(path: str, *args: str) -> str:
    try:
        return subprocess.run(["git", "-C", path, *args], capture_output = True, text = True, timeout = 60).stdout.strip()
    except Exception as exc:  # noqa: BLE001
        return f"error: {exc}"


def hits(path: str, rel: str, needle: str) -> int:
    p = Path(path) / rel
    try:
        return p.read_text(encoding = "utf-8", errors = "replace").count(needle)
    except OSError:
        return -1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("states")
    ap.add_argument("states_aa")
    ap.add_argument("--base-sha", required = True)
    ap.add_argument("--marker", action = "append", default = [])
    a = ap.parse_args()
    st = json.loads(Path(a.states).read_text(encoding = "utf-8"))
    aa = json.loads(Path(a.states_aa).read_text(encoding = "utf-8"))
    markers = [m.split("::", 1) for m in a.marker]
    out = {"base_sha": a.base_sha, "patch": st.get("patch"), "states": {}, "aa": aa.get("paths"), "problems": []}
    for name, path in st["paths"].items():
        row = {"path": path, "head": git(path, "rev-parse", "HEAD"), "commit_listed": (st.get("commits") or {}).get(name),
               "log": git(path, "log", "--oneline", "-3"), "status": git(path, "status", "--porcelain", "--untracked-files=no"),
               "markers": {f"{rel}::{n}": hits(path, rel, n) for rel, n in markers}}
        out["states"][name] = row
        print(f"ARM-ASSERT state={name} path={path} HEAD={row['head']} listed={row['commit_listed']}", flush = True)
        print(f"ARM-ASSERT   log: {row['log']!r}", flush = True)
        for k, v in row["markers"].items():
            print(f"ARM-ASSERT   marker {k}: {v}", flush = True)
    b, h = out["states"].get("base"), out["states"].get("head")
    if not b or not h:
        out["problems"].append("states file lacks base / head")
    else:
        if not b["head"].startswith(a.base_sha):
            out["problems"].append(f"base HEAD {b['head']} is not origin/main {a.base_sha}")
        if any(v != 0 for v in b["markers"].values()):
            out["problems"].append(f"base carries a head marker: {b['markers']}")
        if any(v <= 0 for v in h["markers"].values()):
            out["problems"].append(f"head lacks a marker: {h['markers']}")
        if h["head"] == b["head"] and not h["status"]:
            out["problems"].append("head HEAD equals base HEAD with a clean tree: the patch is not applied")
    pa = aa.get("paths") or {}
    if b and (pa.get("base") != b["path"] or pa.get("head") != b["path"]):
        out["problems"].append(f"A/A states do not both point at the base checkout: {pa}")
    Path(a.states).with_name("arm_assert.json").write_text(json.dumps(out, indent = 1), encoding = "utf-8")
    for p in out["problems"]:
        print(f"ARM-ASSERT FAIL: {p}", flush = True)
    print("ARM-ASSERT " + ("OK" if not out["problems"] else "FAILED"), flush = True)
    return 1 if out["problems"] else 0


if __name__ == "__main__":
    sys.exit(main())
