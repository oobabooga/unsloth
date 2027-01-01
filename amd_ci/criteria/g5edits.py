#!/usr/bin/env python3
"""Criteria for probes/g5edits_probe.py: a photo sent to /v1/images/edits comes back edited in its own shape; before, the address did not exist."""
TITLE = "Photo edits over /v1/images/edits with the openai client, FLUX.2 klein 4B, gfx1151"
MODE = "differential"
NEEDS = []
def _a(o, k): return ((o or {}).get("answers") or {}).get(k) or {}
def gates(obs):
    b, h = obs.get("base") or {}, obs.get("head") or {}
    return [("each side ran its own tree", bool(b.get("own_tree") and h.get("own_tree")), str((b.get("error"), h.get("error")))[-500:]),
            ("the photo is the same on both", _a(b, "photo").get("sha") is not None and _a(b, "photo").get("sha") == _a(h, "photo").get("sha"), "")]
def base_shows_defect(o):
    x = _a(o, "edit"); return x.get("status") in (404, 405) and _a(o, "to_generations").get("status") == 200, f"edits {x.get('status')}, a photo sent to generations {_a(o, 'to_generations').get('status')}"
def head_is_fixed(o):
    m, s = _a(o, "masked"), _a(o, "streamed"); shape = [832, 1248]
    ok = all(_a(o, k).get("size") == shape for k in ("edit", "masked", "two_photos", "streamed")) and _a(o, "edit_sized").get("size") == [768, 768]
    ok = ok and m.get("changed_inside", 0) > 5 * m.get("changed_outside", 1e9) and s.get("events") == ["image_edit.completed"] and s.get("said") == "832x1248" and s.get("sha") is not None and s.get("sha") == _a(o, "edit_again").get("sha")
    ok = ok and _a(o, "not_a_photo").get("status") == 400 and _a(o, "to_generations").get("status") == 400
    return ok, str({k: _a(o, k).get("size") or _a(o, k).get("status") for k in ("edit", "edit_sized", "masked", "two_photos", "streamed", "edit_again", "not_a_photo", "to_generations")})[:900]
def table(obs):
    k = ("status", "size", "s", "sha", "changed_inside", "changed_outside", "events", "refused")
    return "\n".join(["| state | request | " + " | ".join(k) + " |", "|---" * (len(k) + 2) + "|"] + [f"| {s} | {n} | " + " | ".join(str(x.get(c))[:200].replace("|", "/").replace("\n", " ") for c in k) + " |" for s in ("base", "head") for n, x in ((obs.get(s) or {}).get("answers") or {}).items()])
