#!/usr/bin/env python3
"""Tests for scaffold_diffusion.py's --plan Linux split (bounded exclusive jobs, comparisons kept whole, a trial per
job, untimed cells on a shared job). CPU only, no network:

  python -m pytest diffusion_bench/amd/test_split_sweep.py -q      (or run this file directly)
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import scaffold_diffusion as SD  # noqa: E402

SHA = "0123456789abcdef0123456789abcdef01234567"


def items_for(comps: list, timed: bool = True) -> list:
    """Slot items as plan.py writes them: per comparison (id, family, n cells, minutes each) its cells in order,
    arms A / B with ABBA blocks and an A/A repeat."""
    out = []
    for cid, fam, n, mins in comps:
        for i in range(n):
            out.append({"tag": f"{cid}__{'ab'[i % 2]}{i}", "comparison": cid, "family": fam, "timed": timed,
                        "stack": "studio" if i % 2 == 0 else "baseline", "est_min": mins})
    return out


def cmin_of(measured = None, default = 10.0):
    return lambda it: SD.cell_minutes(it, measured or {}, default)


def test_parts_bounded_and_comparisons_whole():
    comps = [(f"c{k}", f"fam{k % 3}", 4, 2.5) for k in range(12)]   # 12 comparisons x 4 cells x 2.5 min
    items = items_for(comps)
    parts = SD.split_parts(items, 45.0, cmin_of(), setup_min = 15.0)
    assert len(parts) > 1
    assert all(p["mode"] == "exclusive" for p in parts)
    for p in parts:
        assert p["est_min"] <= 45.0 and not p["over"], p
    seen = [it["tag"] for p in parts for g in p["groups"] for it in g["items"]]
    assert sorted(seen) == sorted(it["tag"] for it in items)          # every cell exactly once
    owner = {}
    for k, p in enumerate(parts):
        for g in p["groups"]:
            for it in g["items"]:
                assert owner.setdefault(it["comparison"], k) == k     # both arms + A/A of a comparison: one job


def test_single_oversized_comparison_alone_and_flagged():
    items = items_for([("big", "wan", 8, 20.0), ("s1", "zimg", 2, 3.0), ("s2", "zimg", 2, 3.0)])
    parts = SD.split_parts(items, 45.0, cmin_of(), setup_min = 15.0)
    big = [p for p in parts if any(g["key"] == "big" for g in p["groups"])]
    assert len(big) == 1 and [g["key"] for g in big[0]["groups"]] == ["big"] and big[0]["over"]
    assert all(not p["over"] for p in parts if p is not big[0])


def test_untimed_to_shared_and_trial_excluded():
    items = ([{"tag": "trial__vm", "trial": True, "timed": False, "comparison": None, "est_min": 1.0}]
             + items_for([("t1", "f", 2, 2.0)]) + items_for([("q1", "f", 2, 2.0)], timed = False))
    parts = SD.split_parts(items, 45.0, cmin_of(), setup_min = 15.0)
    modes = {p["mode"]: [g["key"] for g in p["groups"]] for p in parts}
    assert modes == {"exclusive": ["t1"], "shared": ["q1"]}
    assert "trial__vm" not in {it["tag"] for p in parts for g in p["groups"] for it in g["items"]}


def test_estimates_measured_then_plan_then_default():
    it = {"tag": "x", "est_min": 3.0}
    assert SD.cell_minutes(it, {"x": 7.5}, 10.0) == 7.5
    assert SD.cell_minutes(it, {}, 10.0) == 3.0
    assert SD.cell_minutes({"tag": "y", "est_min": 0}, {}, 10.0) == 10.0
    with tempfile.TemporaryDirectory() as d:
        rec = Path(d) / "base" / "x" / "record.json"
        rec.parent.mkdir(parents = True)
        rec.write_text(json.dumps({"tag": "x", "load_s": 60, "renders": [{"wall_s": 30}, {"wall_s": 30}]}))
        (Path(d) / "m.json").write_text(json.dumps({"z": 4}))
        m = SD.load_measured([Path(d), Path(d) / "m.json"])
        assert abs(m["x"] - 2.0) < 1e-9 and m["z"] == 4.0


def test_fetch_counted_once_per_family():
    items = items_for([("a", "fam", 1, 1.0), ("b", "fam", 1, 1.0)])
    _, groups = SD.group_items(items)
    m = SD.part_minutes(groups, cmin_of(), lambda g: 30.0, 0.0)
    assert m == 30.0 + 2 * 0.5 + 2.0 + 1.0                            # one fetch, trial x2, cells, head A/A


def test_expensive_family_never_split_cheap_family_may_be():
    # no runner cache: a family downloading 60 min is one part (one download), even over the bound; a family with
    # a 2 min download is split by comparison
    items = items_for([("v1", "vid", 2, 10.0), ("v2", "vid", 2, 10.0), ("v3", "vid", 2, 10.0),
                       ("i1", "img", 4, 5.0), ("i2", "img", 4, 5.0), ("i3", "img", 4, 5.0)])
    fetch = lambda g: 60.0 if g["family"] == "vid" else 2.0                          # noqa: E731
    parts = SD.split_parts(items, 45.0, cmin_of(), fetch, setup_min = 10.0)
    vid = [p for p in parts if any(g["family"] == "vid" for g in p["groups"])]
    assert len(vid) == 1 and {g["key"] for g in vid[0]["groups"]} == {"v1", "v2", "v3"} and vid[0]["over"]
    img = [p for p in parts if any(g["family"] == "img" for g in p["groups"])]
    assert len(img) > 1 and all(not p["over"] for p in img)
    # raising the refetch limit lets the expensive family split too
    parts = SD.split_parts(items, 45.0, cmin_of(), fetch, setup_min = 10.0, max_refetch_min = 100.0)
    assert len([p for p in parts if any(g["family"] == "vid" for g in p["groups"])]) == 3


def test_disabled_split_is_one_part():
    # --max-job-min 0 keeps the old layout; split_parts with an unbounded cap gives one exclusive part
    items = items_for([(f"c{k}", "f", 2, 5.0) for k in range(10)])
    assert len(SD.split_parts(items, float("inf"), cmin_of())) == 1


def _plan(tmp: Path) -> Path:
    cells, slots, comps = [], [], []
    vm_id = "amd-gfx1151-linux-1"

    def cell(tag, stack, purpose = "timing"):
        return {"tag": tag, "backend": stack, "card": "z-image-turbo", "model": "Tongyi-MAI/Z-Image-Turbo",
                "n": 3, "warmup": 1, "options": {"target": {"name": "amd:gfx1151-linux", "vm_id": vm_id},
                                                 "arm": {"stack": stack, "purpose": purpose}}}
    cells.append(cell("trial__" + vm_id, "studio", "trial"))
    slots.append([{"tag": "trial__" + vm_id, "trial": True, "timed": False, "comparison": None, "est_min": 2.0}])
    for k in range(6):
        cid = f"cmp{k}"
        comps.append({"id": cid, "family": "z-image-turbo", "disk_gib": 4})
        for i, stack in enumerate(("studio", "baseline", "baseline", "studio")):        # ABBA
            tag = f"{cid}__{stack}_{i}"
            cells.append(cell(tag, stack))
            slots.append([{"tag": tag, "comparison": cid, "family": "z-image-turbo", "timed": True,
                           "stack": stack, "est_min": 3.0}])
    comps.append({"id": "qual", "family": "z-image-turbo", "disk_gib": 4})
    for i, stack in enumerate(("studio", "baseline")):
        tag = f"qual__{stack}"
        cells.append(cell(tag, stack, "quality"))
        slots.append([{"tag": tag, "comparison": "qual", "family": "z-image-turbo", "timed": False,
                       "stack": stack, "est_min": 3.0}])
    plan = {"name": "splittest", "cells": cells, "comparisons": comps,
            "revisions": {"unsloth_sha": SHA, "bline_ref": "v0.0.1"},
            "vms": [{"vm_id": vm_id, "target": "amd:gfx1151-linux", "purpose": "timing", "lanes": 1,
                     "comparisons": [c["id"] for c in comps], "slots": slots, "est_min": 90.0}]}
    p = tmp / "plan.json"
    p.write_text(json.dumps(plan))
    return p


def _scaffold(tmp: Path, *extra) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(HERE / "scaffold_diffusion.py"), "--plan", str(_plan(tmp)),
                           "--vm", "amd-gfx1151-linux-1", "--out", str(tmp / "ci"), "--branch", "amd-ci-split",
                           *extra], capture_output = True, text = True, timeout = 600)


def test_scaffold_plan_writes_bounded_parts():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        r = _scaffold(tmp, "--max-job-min", "45")
        assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
        meta = json.loads((tmp / "ci" / "parts.json").read_text())
        parts = meta["parts"]
        excl = [p for p in parts if p["mode"] == "exclusive"]
        shared = [p for p in parts if p["mode"] == "shared"]
        assert len(excl) >= 2 and len(shared) == 1
        assert excl[0]["dir"] == str(tmp / "ci") and excl[0]["branch"] == "amd-ci-split"     # part 1 keeps --out
        assert all(p["est_min"] <= 45 for p in excl)
        for p in parts:
            wf = Path(p["workflow"]).read_text()
            assert len(re.findall(r"^  p\d+_cells:", wf, re.M)) == 1                         # ONE job per part
            only = re.findall(r"--only (\S+)", wf)
            assert only[0].startswith("trial__") and only[1:] == p["cells"]                  # trial first
            assert f"--state-only head={p['trial']}" in wf                                   # head warms up too
            spec = json.loads((Path(p["dir"]) / "diffusion_bench" / "specs"
                               / "plan_amd-gfx1151-linux-1.json").read_text())
            assert [c["tag"] for c in spec["cells"]] == [p["trial"]] + p["cells"]
            assert {c["id"] for c in spec["comparisons"]} == set(p["comparisons"])
            if p["mode"] == "exclusive":
                assert "group: amd-ci-gfx1151-gpu\n" in wf and "AMD_CI_SHARED_GPU" not in wf
                assert "exclusive GPU" in wf
            else:
                assert "concurrency:" not in wf and 'AMD_CI_SHARED_GPU: "1"' in wf
                assert p["cells"] == ["qual__studio", "qual__baseline"]
        cmp_of = {}
        for k, p in enumerate(parts):
            for t in p["cells"]:
                assert cmp_of.setdefault(t.split("__")[0], k) == k
        assert "push_queue.py submit --dir" in r.stdout


def test_scaffold_plan_no_split_keeps_old_layout():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        r = _scaffold(tmp, "--max-job-min", "0")
        assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
        wf = (tmp / "ci" / ".github" / "workflows" / "amd-ci-split.yml").read_text()
        assert "  t0_trial:" in wf and "  m1_cells:" in wf and not (tmp / "ci" / "parts.json").exists()
        assert not (tmp / "ci-p2").exists()


if __name__ == "__main__":
    fails = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("ok  ", name)
            except AssertionError as e:
                fails += 1
                print("FAIL", name, e)
    sys.exit(1 if fails else 0)
