#!/usr/bin/env python3
"""Tests for the 2026-12-09 Windows diffusion_bench harness fixes in scaffold_diffusion.py. CPU only, no network:

  python -m pytest diffusion_bench/amd/test_scan_1209.py -q      (or run this file directly)

  - a regression run whose base is narrowed below its head (`--state-only 'base=trial__*'`) is refused at scaffold
    time: criteria_common's subset gate made every such run INCONCLUSIVE (19 of 28 Windows failures);
  - a --spec named as the branch names it ("diffusion_bench/specs/x.json") resolves from any cwd, and an
    unreadable spec still ships studio_test_kit (runs 48223301118 / 48223307862: "studio_test_kit not found").
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import scaffold_diffusion as SD  # noqa: E402

CELLS = [{"tag": "trial__amd-gfx1151-windows-1"}, {"tag": "flux_c1__s_int8_auto__k1p0"},
         {"tag": "flux_c1__c_int8__k1p2"}, {"tag": "skipped_one", "skip": True}]


def test_base_narrowed_below_head_is_refused():
    toks = ["--spec", "x.json", "--only", "trial__amd-gfx1151-windows-1", "--only", "flux_c1__s_int8_auto__k1p0",
            "--only", "flux_c1__c_int8__k1p2", "--state-only", "base=trial__*"]
    why = SD.state_only_problem(toks, CELLS, "regression")
    assert why and "2 head cell(s) never run at base" in why and "flux_c1__c_int8__k1p2" in why
    # the `--flag=value` spelling is read the same way
    assert SD.state_only_problem(["--only=flux_*", "--state-only=base=trial__*"], CELLS, "regression")
    # without the spec's cells the patterns decide
    assert SD.state_only_problem(toks, [], "regression")


def test_allowed_state_only_shapes_pass():
    # head narrowed (the A/A reference point gen_workflow emits), same cells at both, or a base pattern covering head
    assert SD.state_only_problem(["--only", "flux_*", "--state-only", "head=flux_c1__c_int8__k1p2"], CELLS,
                                 "regression") is None
    assert SD.state_only_problem(["--state-only", "base=h3", "--state-only", "head=h3"], [{"tag": "h3"}],
                                 "regression") is None
    assert SD.state_only_problem(["--only", "flux_c1__c_*", "--state-only", "base=flux_*"], CELLS,
                                 "regression") is None
    assert SD.state_only_problem(["--only", "a_*"], CELLS, "regression") is None
    # differential mode has no subset gate
    assert SD.state_only_problem(["--only", "flux_*", "--state-only", "base=trial__*"], CELLS, "differential") is None


def test_head_default_selection_is_the_probes():
    # no --only and no head pattern: the probe runs DEFAULT_ONLY at head, which base=zimg_* does not cover
    why = SD.state_only_problem(["--state-only", "base=zimg_*"], [], "regression")
    assert why and "never run at base" in why
    assert SD.state_only_problem(["--state-only", "base=*"], [], "regression") is None


def test_spec_named_as_in_the_branch_resolves_from_any_cwd():
    with tempfile.TemporaryDirectory() as d:
        code = ("import sys; sys.path[:0] = [sys.argv[1], sys.argv[2]]; import scaffold_diffusion as S; "
                "print(len(S.spec_cells('diffusion_bench/specs/amd_strix_small.json')))")
        r = subprocess.run([sys.executable, "-c", code, str(HERE), str(HERE.parent)], cwd = d, capture_output = True,
                           text = True, timeout = 120)
        assert r.returncode == 0 and int(r.stdout.strip() or 0) > 0, r.stdout + r.stderr


def test_scaffold_refuses_before_writing_anything():
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "ci"
        r = subprocess.run([sys.executable, str(HERE / "scaffold_diffusion.py"), "--pr", "1", "--windows",
                            "--out", str(out), "--only", "zimg_*", "--probe-extra", "--state-only 'base=tiny_*'"],
                           capture_output = True, text = True, timeout = 300)
        assert r.returncode != 0 and "refusing" in (r.stdout + r.stderr) and not out.exists(), r.stdout + r.stderr


def test_unreadable_spec_still_ships_the_kit():
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "ci"
        r = subprocess.run([sys.executable, str(HERE / "scaffold_diffusion.py"), "--pr", "1", "--windows",
                            "--out", str(out), "--spec", "diffusion_bench/specs/not_there.json"], cwd = d,
                           capture_output = True, text = True, timeout = 300)
        assert r.returncode == 0, r.stdout[-800:] + r.stderr[-800:]
        assert (out / "studio_test_kit" / "lifecycle.py").is_file() and "shipping studio_test_kit" in r.stdout


if __name__ == "__main__":
    import pytest

    sys.exit(pytest.main([__file__, "-q"]))
