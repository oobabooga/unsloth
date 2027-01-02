#!/usr/bin/env python3
"""Self-test for the AMD CI toolkit.

The toolkit's whole claim is that its verdicts mean something, so the parts that
could quietly turn a non-result into a pass are the parts that need testing:
the VOID rule, the added-tests-are-not-a-regression rule, and the lint rules
that each correspond to a CI run someone already lost.

Run: python amd_ci/selftest.py
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "lib"))
# scaffold.py's Windows-leg detection reads the PR through gh: off for every test but the ones that feed it
# AMD_CI_SCAFFOLD_PR_INFO (test_scan_1212_windows_leg).
os.environ["AMD_CI_SCAFFOLD_DETECT"] = "0"

FAILURES: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    print(f"  {'ok  ' if cond else 'FAIL'} {name}" + (f"  ({detail})" if detail and not cond else ""))
    if not cond:
        FAILURES.append(f"{name}: {detail}")


def _load(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_void_rule() -> None:
    print("\nThe VOID rule (a green head with no base failure is not a pass)")
    diff = _load(ROOT / "lib" / "differential.py")

    class Crit:
        MODE = "differential"
        base_shows_defect = staticmethod(lambda o: o.get("broken", False))
        head_is_fixed = staticmethod(lambda o: not o.get("broken", False))

    v, _ = diff._decide(Crit, {"base": {"broken": False}, "head": {"broken": False}}, [])
    check("base clean + head clean -> VOID, not CONFIRMED", v == "VOID", f"got {v}")

    v, _ = diff._decide(Crit, {"base": {"broken": True}, "head": {"broken": False}}, [])
    check("base broken + head clean -> CONFIRMED", v == "CONFIRMED", f"got {v}")

    v, _ = diff._decide(Crit, {"base": {"broken": True}, "head": {"broken": True}}, [])
    check("base broken + head broken -> FIX_INCOMPLETE", v == "FIX_INCOMPLETE", f"got {v}")

    v, _ = diff._decide(Crit, {"base": {"broken": True}, "head": {"broken": False}},
                        [("a gate", False, "")])
    check("failed gate outranks everything -> INCONCLUSIVE", v == "INCONCLUSIVE", f"got {v}")
    _, why = diff._decide(Crit, {"base": {"broken": True}, "head": {"broken": False}},
                          [("ran", True, "2 states"), ("ROCm torch", False, "hip None,\n  torch 2.9+cpu"), ("quiet GPU", False, "")])
    check("the reason names the failed gates, the first with its evidence on one line",
          why == "gate failed: ROCm torch (hip None, torch 2.9+cpu); also failed: quiet GPU", why)
    with tempfile.TemporaryDirectory() as td:
        (Path(td) / "verdict.json").write_text(json.dumps({"verdict": "INCONCLUSIVE", "why": "gate failed: x (5%\nof y)"}))
        r = subprocess.run([sys.executable, str(ROOT / "lib" / "announce.py"), td], capture_output = True, text = True,
                           env = {k: v for k, v in os.environ.items() if k != "GITHUB_STEP_SUMMARY"})
    check("and the annotation says it, on its one line", r.returncode == 1 and "INCONCLUSIVE - gate failed: x (5%25 of y). "
          in r.stdout and r.stdout.count("\n") == 1, r.stdout)

    v, _ = diff._decide(Crit, {"head": {"broken": False}}, [])
    check("missing base state -> VOID", v == "VOID", f"got {v}")


def test_added_tests_are_not_a_regression() -> None:
    print("\nAdded tests are not a regression (the trap that misread 237 -> 260)")
    crit = _load(ROOT / "criteria" / "pytest_no_regression.py")

    base = {"failed": [], "n_passed": 237, "n_failed": 0}
    head = {"failed": ["tests/t_new.py::test_added_and_failing"], "n_passed": 260, "n_failed": 1}
    worse, why = crit.head_is_worse(base, head)
    check("a NEW failing test at head is a regression", worse, why)

    base = {"failed": ["tests/t.py::flaky"], "n_passed": 100}
    head = {"failed": ["tests/t.py::flaky"], "n_passed": 123}
    worse, why = crit.head_is_worse(base, head)
    check("same failure at both states is NOT a regression", not worse, why)
    check("and it is reported as pre-dating the change", "pre-dates" in why, why)

    base = {"failed": ["tests/t.py::broken"], "n_passed": 100}
    head = {"failed": [], "n_passed": 101}
    worse, why = crit.head_is_worse(base, head)
    check("a fix is not a regression", not worse, why)
    check("and the newly passing test is named", "newly passing" in why, why)


def test_probe_skips_tests_absent_at_a_state() -> None:
    print("\nA test file added by the PR is absent at base, not a failure there")
    with tempfile.TemporaryDirectory() as td:
        base = Path(td) / "base" / "studio" / "backend" / "tests"
        base.mkdir(parents = True)
        (base.parent / "tests" / "t_old.py").write_text("def test_a():\n    assert True\n")
        out = Path(td) / "obs.json"
        subprocess.run([sys.executable, str(ROOT / "probes" / "pytest_probe.py"),
                        "--state", "base", "--checkout", str(Path(td) / "base"),
                        "--out", str(out), "--tests", "tests/t_old.py", "tests/t_new.py"],
                       capture_output = True)
        obs = json.loads(out.read_text())
        check("absent file is recorded, not run", obs.get("absent_at_this_state") == ["tests/t_new.py"],
              str(obs.get("absent_at_this_state")))
        check("present file is still selected", obs.get("selected") == ["tests/t_old.py"],
              str(obs.get("selected")))
        check("no spurious failure from the absent file", obs.get("n_failed", 0) == 0,
              str(obs.get("n_failed")))


def test_probe_reads_the_summary_under_output_printed_after_it() -> None:
    print("\nOutput printed after pytest's summary (atexit logging) does not hide the counts")
    with tempfile.TemporaryDirectory() as td:
        tests = Path(td) / "c" / "studio" / "backend" / "tests"
        tests.mkdir(parents = True)
        (tests / "t_noisy.py").write_text(
            "import atexit\n"
            "atexit.register(lambda: print(('x' * 200 + chr(10)) * 300))\n"
            "def test_ok():\n    assert True\n"
            "class TestK:\n    def test_bad(self):\n        assert False\n")
        out = Path(td) / "obs.json"
        subprocess.run([sys.executable, str(ROOT / "probes" / "pytest_probe.py"),
                        "--state", "head", "--checkout", str(Path(td) / "c"),
                        "--out", str(out), "--tests", "tests/t_noisy.py"],
                       capture_output = True)
        obs = json.loads(out.read_text())
        check("counts come from pytest's own report", (obs.get("n_passed"), obs.get("n_failed")) == (1, 1),
              f"{obs.get('counts_from')}: {obs.get('summary_line')}")
        check("the failing test is named by node id",
              obs.get("failed") == ["tests/t_noisy.py::TestK::test_bad"], str(obs.get("failed")))
        check("the summary line is found under the noise", obs.get("summary_line") == "1 failed, 1 passed"
              or str(obs.get("summary_line", "")).startswith("1 failed, 1 passed"), str(obs.get("summary_line")))


def test_a_broken_teardown_is_judged_and_a_relative_out_keeps_its_junit() -> None:
    print("\nA teardown error counts as collected; a relative --out still writes and reads its junit file")
    crit = _load(ROOT / "criteria" / "pytest_no_regression.py")
    with tempfile.TemporaryDirectory() as td:
        tests = Path(td) / "c" / "studio" / "backend" / "tests"
        tests.mkdir(parents = True)
        (tests / "t_teardown.py").write_text(
            "import pytest\n"
            "@pytest.fixture\ndef broken():\n    yield\n    raise RuntimeError('teardown')\n"
            "def test_ok(broken):\n    assert True\n")
        subprocess.run([sys.executable, str(ROOT / "probes" / "pytest_probe.py"),
                        "--state", "head", "--checkout", "c", "--out", "obs.json",
                        "--tests", "tests/t_teardown.py"],
                       capture_output = True, cwd = td)
        obs = json.loads((Path(td) / "obs.json").read_text())
        check("the junit file sits next to the observation and was read",
              (Path(td) / "obs.junit.xml").exists() and obs.get("counts_from") == "junit",
              str(obs.get("counts_from")))
        check("the teardown error is recorded", obs.get("n_error") == 1 and obs.get("errors"), str(obs.get("errors")))
        collected = [ok for name, ok, _ in crit.gates({"base": obs, "head": obs}) if "collected" in name]
        check("a run whose only result is an error still passes the collected gate", collected and all(collected),
              str(collected))


def test_inherited_test_methods_keep_their_collected_identity() -> None:
    print("\nA method inherited from another module is identified by the class that collected it")
    crit = _load(ROOT / "criteria" / "pytest_no_regression.py")
    with tempfile.TemporaryDirectory() as td:
        tests = Path(td) / "c" / "studio" / "backend" / "tests"
        tests.mkdir(parents = True)
        (tests / "common.py").write_text("class Base:\n    def test_common(self):\n        assert False\n")
        for mod, cls in (("t_a", "TestA"), ("t_b", "TestB")):
            (tests / f"{mod}.py").write_text(f"from common import Base\nclass {cls}(Base):\n    pass\n")
        subprocess.run([sys.executable, str(ROOT / "probes" / "pytest_probe.py"),
                        "--state", "head", "--checkout", "c", "--out", "obs.json",
                        "--tests", "tests/t_a.py", "tests/t_b.py"],
                       capture_output = True, cwd = td)
        obs = json.loads((Path(td) / "obs.json").read_text())
        a, b = "tests/t_a.py::TestA::test_common", "tests/t_b.py::TestB::test_common"
        check("both failures keep their own node id", obs.get("failed") == [a, b], str(obs.get("failed")))
        worse, why = crit.head_is_worse(dict(obs, failed = [a], n_failed = 1), obs)
        check("a new failure in the second subclass is a regression", worse, why)


def test_hip_context_probe_keeps_an_observation_printed_over_at_exit() -> None:
    print("\nA Studio module that prints at interpreter exit keeps the HIP probe's reading; one that crashes there is an error")
    probe = _load(ROOT / "probes" / "hip_context_probe.py")
    for label, at_exit in (("print", "print('shutdown complete')"), ("crash", "os._exit(7)")):
        with tempfile.TemporaryDirectory() as td:
            hw = Path(td) / "c" / "studio" / "backend" / "utils" / "hardware"
            hw.mkdir(parents = True)
            for d in (hw, hw.parent):
                (d / "__init__.py").write_text("")
            (hw / "hardware.py").write_text(
                f"import atexit, os\natexit.register(lambda: {at_exit})\n"
                "def detect_hardware():\n    return 'fake'\n")
            out = Path(td) / "obs.json"
            argv, steps = sys.argv, probe.STEPS
            try:
                probe.STEPS = ("studio_detect_hardware",)
                sys.argv = ["hip_context_probe.py", "--state", "head", "--checkout", str(Path(td) / "c"),
                            "--out", str(out), "--repeats", "1"]
                probe.main()
            finally:
                sys.argv, probe.STEPS = argv, steps
            run = json.loads(out.read_text())["steps"]["studio_detect_hardware"][0]
            if label == "print":
                check("the child's observation survives its exit-time output",
                      "error" not in run and run.get("value") == "fake", str(run)[:300])
            else:
                check("a crash at exit is an error and the measurement is kept",
                      run.get("rc") == 7 and run.get("error") and run.get("value") == "fake", str(run)[:300])


def test_the_suite_ceiling_is_its_own_limit() -> None:
    print("\nThe whole-run ceiling is --suite-timeout, not the per-test --timeout")
    with tempfile.TemporaryDirectory() as td:
        tests = Path(td) / "c" / "studio" / "backend" / "tests"
        tests.mkdir(parents = True)
        (tests / "t_slow.py").write_text("import time\ndef test_slow():\n    time.sleep(30)\n")
        t = time.monotonic()
        subprocess.run([sys.executable, str(ROOT / "probes" / "pytest_probe.py"),
                        "--state", "head", "--checkout", "c", "--out", "obs.json", "--timeout", "900",
                        "--suite-timeout", "3", "--tests", "tests/t_slow.py"],
                       capture_output = True, cwd = td)
        took = time.monotonic() - t
        obs = json.loads((Path(td) / "obs.json").read_text())
        check("the run is cut at the suite ceiling and says so",
              obs.get("rc") == -1 and "--suite-timeout 3s" in obs.get("stderr_tail", "") and took < 25,
              f"rc={obs.get('rc')} took={took:.1f}s {obs.get('stderr_tail')}")


def test_hip_probe_counts_a_drm_client_once() -> None:
    print("\nTwo fds of one DRM client report its memory once; two clients add up")
    import io
    import types
    src = _load(ROOT / "probes" / "hip_context_probe.py")._CHILD
    body = src[src.index("def drm():"):src.index("def kfd():")]
    fdinfo = {
        "3": "drm-pdev:\t0000:c3:00.0\ndrm-client-id:\t7\ndrm-memory-vram:\t131072 KiB\n",
        "4": "drm-pdev:\t0000:c3:00.0\ndrm-client-id:\t7\ndrm-memory-vram:\t131072 KiB\n",
        "5": "drm-pdev:\t0000:c3:00.0\ndrm-client-id:\t9\ndrm-memory-vram:\t1024 KiB\n",
    }
    fake_os = types.SimpleNamespace(listdir = lambda d: list(fdinfo), readlink = lambda p: "/dev/dri/renderD128")
    ns = {"os": fake_os, "open": lambda p: io.StringIO(fdinfo[p.rsplit("/", 1)[1]])}
    exec(body, ns)
    got = ns["drm"]().get("drm-memory-vram")
    check("duplicated fds of client 7 count once, client 9 adds", got == (131072 + 1024) * 1024, str(got))


def test_hip_context_criteria_need_a_counter_that_can_see() -> None:
    print("\nKFD criteria: a blind memory counter is INCONCLUSIVE, a new KFD process at head is a regression")
    crit = _load(ROOT / "criteria" / "hip_context_regression.py")
    mib = 1 << 20

    def run(opened, gpu_bytes = 0):
        return [{"torch_hip": "7.1", "value": 1, "end": {"kfd_process": opened, "gpu_bytes": gpu_bytes}}]

    def state(alloc_bytes, studio_opened, context_bytes = 6 * mib):
        steps = {s: run(s != "import_torch") for s in crit.TORCH_STEPS}
        steps["allocate_256mib"] = run(True, context_bytes + alloc_bytes)
        steps["allocate_256mib"][0]["before_alloc"] = {"kfd_process": True, "gpu_bytes": context_bytes}
        steps["studio_detect_hardware"] = run(studio_opened)
        return {"kfd_sysfs": True, "steps": steps}

    blind = {"base": state(0, True), "head": state(0, True)}
    check("a counter that misses a 256 MiB allocation fails a gate",
          not all(ok for _, ok, _ in crit.gates(blind)))
    big_context = {"base": state(0, True, 220 * mib), "head": state(0, True, 220 * mib)}
    check("a blind counter is caught even when the context alone reads 220 MiB",
          not all(ok for _, ok, _ in crit.gates(big_context)))
    seeing = {"base": state(256 * mib, False), "head": state(256 * mib, False)}
    check("a counter that sees it passes every gate", all(ok for _, ok, _ in crit.gates(seeing)),
          str([g for g in crit.gates(seeing) if not g[1]]))
    worse, why = crit.head_is_worse(state(256 * mib, False), state(256 * mib, True))
    check("a Studio step that newly opens a KFD process is a regression", worse, why)
    same, why = crit.head_is_worse(state(256 * mib, True), state(256 * mib, True))
    check("the same behaviour at both states is not", not same, why)


def test_lint_rules_fire() -> None:
    print("\nLint rules fire on the shapes that cost real runs")
    lint = _load(ROOT / "lib" / "lint_workflow.py")

    f = lint.lint_text("x", "set -uo pipefail\nfoo bar\nrc=$?\n")
    check("E001 errexit swallowing rc", any(c == "E001" for c, _, _ in f))
    f = lint.lint_text("x", "set +e\nset -uo pipefail\nfoo bar\nrc=$?\n")
    check("E001 silent once `set +e` present", not any(c == "E001" for c, _, _ in f))

    f = lint.lint_text("x", 'pkill -f "probe_9362.py holder"\n')
    check("E002 self-matching pkill", any(c == "E002" for c, _, _ in f))

    f = lint.lint_text("x", "set -euo pipefail\nicd=$(ls /a/b*.json 2>/dev/null | head -1)\n")
    check("E005 pipefail glob despite 2>/dev/null", any(c == "E005" for c, _, _ in f))
    f = lint.lint_text("x", "set -euo pipefail\nicd=$(ls /a/b*.json 2>/dev/null | head -1 || true)\n")
    check("E005 silent with `|| true`", not any(c == "E005" for c, _, _ in f))

    f = lint.lint_text("x", "cat <<'PY' > f.txt\n  hello\n  PY\n")
    check("E003 indented heredoc terminator", any(c == "E003" for c, _, _ in f))

    # The shape that broke every GPU job: the toolkit is only at the checkout
    # root, so a relative reference dies once the step enters a state worktree.
    body = 'cd "$AMD_CI_WORK/states/head"\n"$V/bin/python" amd_ci/lib/gate.py --require gpu\n'
    check("E007 relative toolkit path after cd", any(c == "E007" for c, _, _ in lint.lint_text("x", body)))
    fixed = 'cd "$AMD_CI_WORK/states/head"\n"$V/bin/python" "$GITHUB_WORKSPACE/amd_ci/lib/gate.py"\n'
    check("E007 silent once absolute", not any(c == "E007" for c, _, _ in lint.lint_text("x", fixed)))
    back = 'cd "$AMD_CI_WORK/states/head"\ncd "$GITHUB_WORKSPACE"\npython3 amd_ci/lib/gate.py\n'
    check("E007 silent after cd back", not any(c == "E007" for c, _, _ in lint.lint_text("x", back)))
    check("E007 silent with no cd", not any(c == "E007" for c, _, _ in
                                            lint.lint_text("x", "python3 amd_ci/lib/gate.py\n")))

    check("the shipped template is E007-clean",
          not any(c == "E007" for c, _, _ in
                  lint.lint_workflow(ROOT / "templates" / "workflow.yml")))


def test_scaffold_rejects_subdir_prefixed_tests() -> None:
    print("\n--tests carrying the probe's own subdir is refused, not run")
    probe = (ROOT / "probes" / "pytest_probe.py").read_text()
    m = re.search(r'"--subdir",\s*default\s*=\s*"([^"]+)"', probe)
    scaffold = _load(ROOT / "scaffold.py")
    check("scaffold's PYTEST_SUBDIR matches the probe's default",
          m is not None and m.group(1) == scaffold.PYTEST_SUBDIR,
          f"probe={m and m.group(1)} scaffold={scaffold.PYTEST_SUBDIR}")

    with tempfile.TemporaryDirectory() as td:
        base = [sys.executable, str(ROOT / "scaffold.py"), "--pr", "1",
                "--out", str(Path(td) / "o"), "--no-gpu"]
        bad = subprocess.run(base + ["--tests", "studio/backend/tests/test_x.py"],
                             capture_output = True, text = True)
        check("a repo-root path exits non-zero", bad.returncode != 0, bad.stdout + bad.stderr)
        check("and the message gives the corrected path",
              "'tests/test_x.py'" in (bad.stdout + bad.stderr), bad.stdout + bad.stderr)
        good = subprocess.run(base + ["--tests", "tests/test_x.py"],
                              capture_output = True, text = True)
        check("the subdir-relative form is accepted", good.returncode == 0,
              good.stdout + good.stderr)


def test_bounds_are_stated_even_when_there_are_none() -> None:
    print("\nA report always states its reach, including when nothing is missing")
    cap = _load(ROOT / "lib" / "capability.py")
    p = cap.HostProfile()
    p.capabilities = {"rocm": True, "gpu": True}

    s = cap.untested_section(p, ["rocm", "windows", "multi_gpu"])
    check("declared gaps are listed", "**windows**" in s and "**multi_gpu**" in s, s)
    check("a satisfied capability is not listed as a gap", "**rocm**" not in s, s)

    # The under-declaration that made a Windows-only PR look unbounded.
    s = cap.untested_section(p, ["rocm"])
    check("a fully-satisfied NEEDS still renders a section", s.strip() != "", repr(s))
    check("and says it is a claim about the declaration", "DECLARATION" in s, s)

    s = cap.untested_section(p, [])
    check("an absent NEEDS renders a section too", s.strip() != "", repr(s))
    check("and calls the reach unknown", "unknown" in s, s)

    # Observed on the runner: with torch absent, every GPU capability reads
    # False, and the report asserted "this host has no ROCm" about a ROCm box.
    d = cap.HostProfile()
    d.capabilities = {"linux": True}
    d.torch_detection = False
    s = cap.untested_section(d, ["rocm", "windows"])
    check("an unmeasurable capability is UNDETERMINED, not absent",
          "UNDETERMINED" in s.split("- **windows**")[0], s)
    check("and it says so is not a claim about the hardware",
          "Not a statement about the hardware" in s, s)
    check("a genuinely host-derived gap still reads as a gap",
          "needs a Windows host" in s, s)
    d.torch_detection = True
    s = cap.untested_section(d, ["rocm"])
    check("with detection working, absence is reported as absence",
          "UNDETERMINED" not in s, s)


def test_a_non_result_does_not_leave_the_job_green() -> None:
    print("\nVOID/INCONCLUSIVE fail the job; a real finding does not")
    ann = ROOT / "lib" / "announce.py"
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        for verdict, want_rc in [("INCONCLUSIVE", 1), ("VOID", 1), ("CONFIRMED", 0),
                                 ("NO_REGRESSION", 0), ("FIX_INCOMPLETE", 0)]:
            (d / "verdict.json").write_text(json.dumps({"verdict": verdict, "why": "w"}))
            r = subprocess.run([sys.executable, str(ann), str(d)], capture_output = True, text = True)
            check(f"{verdict} -> exit {want_rc}", r.returncode == want_rc,
                  f"rc={r.returncode} {r.stdout}")
        (d / "verdict.json").unlink()
        r = subprocess.run([sys.executable, str(ann), str(d)], capture_output = True, text = True)
        check("a missing verdict is a failure, not a pass", r.returncode == 1, r.stdout)


def test_fixture_failure_is_inconclusive_not_a_pass() -> None:
    print("\nA fixture that never comes up yields no result, not a green one")
    diff = _load(ROOT / "lib" / "differential.py")
    with tempfile.TemporaryDirectory() as td:
        out = Path(td)
        dud = out / "dud.py"
        dud.write_text("import sys\nsys.exit(3)\n")
        proc, info = diff.start_fixture(dud, [], out, sys.executable, timeout = 6)
        check("a fixture that exits is not ready", not info.get("ready"), str(info))
        check("its early exit is recorded", info.get("exited_early") == 3, str(info))
        diff.stop_fixture(proc)

        ok = out / "ok.py"
        ok.write_text(
            "import json,time,sys\n"
            "print(json.dumps({'status':'READY','allocated_gib':4.0}), flush=True)\n"
            "time.sleep(30)\n")
        proc, info = diff.start_fixture(ok, [], out, sys.executable, timeout = 30)
        check("a ready fixture is detected", info.get("ready") is True, str(info))
        check("its payload is captured", info.get("allocated_gib") == 4.0, str(info))
        diff.stop_fixture(proc)
        check("and it is stopped by PID", proc.poll() is not None, "still running")


def test_fixture_metadata_is_not_mistaken_for_a_state() -> None:
    print("\nFixture metadata is not a state")
    diff = _load(ROOT / "lib" / "differential.py")

    class Crit:
        MODE = "differential"
        base_shows_defect = staticmethod(lambda o: o.get("broken", False))
        head_is_fixed = staticmethod(lambda o: not o.get("broken", False))

    obs = {"base": {"broken": True}, "head": {"broken": False},
           "_fixture": {"pid": 1, "ready": True}}
    v, _ = diff._decide(Crit, obs, [])
    check("_fixture is skipped when checking extra states", v == "CONFIRMED", f"got {v}")


def test_spoofed_devices_cannot_satisfy_multi_gpu() -> None:
    print("\nA fabricated device never counts as multi-GPU")
    cap = _load(ROOT / "lib" / "capability.py")

    # The hazard this guards: detect() reads torch.cuda.device_count(), which under
    # the HIP device multiplier reports 2 on a one-GPU box. If that were allowed to
    # satisfy multi_gpu, "Not tested here" would lose the multi-GPU line and a wiring
    # run would read as hardware validation.
    profile = cap.HostProfile(system = "Linux", hip = "7.2.1", gpu_count = 2)
    profile.spoofed_devices = 1
    # capabilities_for is the SHIPPED rule. Rebuilding the dict here instead would
    # test this test's arithmetic and pass while the real rule was broken.
    profile.capabilities = cap.capabilities_for(profile)
    section = cap.untested_section(profile, ["multi_gpu"])

    check("a spoofed second device does not satisfy multi_gpu",
          profile.capabilities["multi_gpu"] is False)
    check("the verdict says the devices were fabricated",
          "FABRICATED" in section, section[:120])
    check("and says what a fabricated device cannot show",
          "sharding" in section and "collectives" in section, section[:200])

    two_real = cap.HostProfile(system = "Linux", hip = "7.2.1", gpu_count = 2)
    check("two REAL devices still do satisfy multi_gpu (the rule is not just off)",
          cap.capabilities_for(two_real)["multi_gpu"] is True)

    honest = cap.HostProfile(system = "Linux", hip = "7.2.1", gpu_count = 1)
    honest.capabilities = cap.capabilities_for(honest)
    check("an unspoofed run says nothing about fabrication",
          "FABRICATED" not in cap.untested_section(honest, ["multi_gpu"]))


def test_linux_gpu_step_hands_the_pytest_probe_its_tests() -> None:
    print("\nthe Linux GPU Differential step passes --tests to the default pytest probe")
    import subprocess, tempfile
    # pytest_probe.py requires --tests. The Linux GPU step spliced only --probe-args, so the
    # default probe died at argparse inside the job on every run that kept the GPU job.
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "ci"
        r = subprocess.run([sys.executable, str(ROOT / "scaffold.py"), "--pr", "1",
                            "--out", str(out), "--branch", "b", "--no-suites",
                            "--tests", "tests/test_x.py"], capture_output = True, text = True)
        wf = out / ".github" / "workflows" / "b.yml"
        text = wf.read_text() if wf.is_file() else ""
        gpu = text[text.find("name: Differential"):]
        check("scaffold succeeds", r.returncode == 0, (r.stdout + r.stderr)[-200:])
        check("the GPU step carries --tests", "-- --tests tests/test_x.py" in gpu, gpu[:400])
        check("no placeholder is left behind", "__" + "DIFF_ARGS" + "__" not in text
              and "__" + "PROBE_ARGS" + "__" not in text)
        check("uv also reads pypi.org in every install step",
              text.count("UV_EXTRA_INDEX_URL=") == text.count("bash install.sh --local")
              and text.count("bash install.sh --local") > 0)


def test_custom_probe_args_follow_the_separator() -> None:
    print("\na custom probe's --probe-args reach it after `--` on both templates")
    import subprocess, tempfile
    # differential.py takes probe args as a REMAINDER; spliced bare, argparse rejected them
    # ("unrecognized arguments") and the job ended with no verdict before probing anything.
    for extra in ([], ["--windows"]):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "ci"
            r = subprocess.run([sys.executable, str(ROOT / "scaffold.py"), "--pr", "1",
                                "--out", str(out), "--branch", "b", *extra,
                                "--probe", "amd_ci/probes/bf16_probe.py",
                                "--criteria", "amd_ci/criteria/bf16_no_regression.py",
                                "--probe-args", "--require-unsloth --unsloth=auto"],
                               capture_output = True, text = True)
            wf = out / ".github" / "workflows" / "b.yml"
            text = wf.read_text(encoding = "utf-8") if wf.is_file() else ""
            label = "windows" if extra else "linux"
            check(f"{label}: scaffold succeeds", r.returncode == 0, (r.stdout + r.stderr)[-200:])
            check(f"{label}: probe args follow `--`", "-- --require-unsloth --unsloth=auto" in text)
            check(f"{label}: no bare probe args",
                  text.count("--require-unsloth --unsloth=auto") == text.count("-- --require-unsloth --unsloth=auto"))
            check(f"{label}: no placeholder is left behind", "__" + "DIFF_ARGS" + "__" not in text)


def test_spoof_flag_targets_the_gpu_job() -> None:
    print("\n--spoof-devices lands in the gpu job, not the suites job")
    import subprocess, tempfile
    # The template carries a Differential step in BOTH jobs. Inserting before the
    # first one puts it in suites, where --no-suites then deletes it: the flag
    # silently does nothing and the workflow lints clean. Observed once.
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "ci"
        r = subprocess.run([sys.executable, str(ROOT / "scaffold.py"), "--pr", "1",
                            "--out", str(out), "--branch", "b", "--no-suites",
                            "--spoof-devices", "1"], capture_output = True, text = True)
        wf = out / ".github" / "workflows" / "b.yml"
        text = wf.read_text() if wf.is_file() else ""
        check("the step survives --no-suites", "device_multiplier.py" in text,
              (r.stdout + r.stderr)[-200:])
        check("it runs before the Differential step",
              "device_multiplier.py" in text and
              text.find("Present extra HIP devices") < text.find("name: Differential"))


def test_a_pytest_run_that_never_ran_is_not_a_pass() -> None:
    print("\nA pytest suite that never ran is not no-regression")
    crit = _load(ROOT / "criteria" / "pytest_no_regression.py")

    # The exact shape seen on the gfx1151 runner: unconditional --timeout with no
    # pytest-timeout plugin, so pytest exits 4 with empty stdout and the reason on
    # stderr. The old gate was "rc is not None", which this satisfies.
    vacuous = {"rc": 4, "n_passed": 0, "n_failed": 0, "n_skipped": 0,
               "stderr_tail": "error: unrecognized arguments: --timeout"}
    failed = [n for n, ok, _ in crit.gates({"base": dict(vacuous), "head": dict(vacuous)}) if not ok]
    check("a usage error is not 'the suite ran'",
          any("actually ran" in n for n in failed), str(failed))

    # Clean exit, nothing collected: comparing zero to zero always looks clean.
    empty = {"rc": 0, "n_passed": 0, "n_failed": 0, "n_skipped": 0}
    failed = [n for n, ok, _ in crit.gates({"base": dict(empty), "head": dict(empty)}) if not ok]
    check("collecting nothing is not a comparison",
          any("collected tests" in n for n in failed), str(failed))

    real = {"rc": 0, "n_passed": 47, "n_failed": 0, "n_skipped": 2}
    failed = [n for n, ok, _ in crit.gates({"base": dict(real), "head": dict(real)}) if not ok]
    check("a real run still passes", not failed, str(failed))

    # rc=1 is tests failing, which IS a run and must be judged, not discarded.
    ran = {"rc": 1, "n_passed": 40, "n_failed": 7, "n_skipped": 0}
    failed = [n for n, ok, _ in crit.gates({"base": dict(ran), "head": dict(ran)}) if not ok]
    check("failing tests still count as having run", not failed, str(failed))


def test_windows_is_reachable_but_docker_on_windows_is_not() -> None:
    print("\nWindows is a target; Docker on Windows still is not")
    cap = _load(ROOT / "lib" / "capability.py")

    # The four Windows AMD runners as measured: Windows, no docker CLI. The point
    # of the split is that ONE gap used to cover both, so a Windows-only change was
    # reported as unreachable when it is now reachable, while a containerised one
    # would become reported as reachable when it is not.
    win = cap.HostProfile(system = "Windows", gpu_count = 0)
    win.docker_cli = False
    win.capabilities = cap.capabilities_for(win)
    check("a Windows runner satisfies `windows`", win.capabilities["windows"] is True)
    check("but not `windows_docker`", win.capabilities["windows_docker"] is False)
    check("nor plain `docker`", win.capabilities["docker"] is False)

    s = cap.untested_section(win, ["windows_docker"])
    check("the docker gap is stated as measured on the runners",
          "not installed" in s and "windows_docker" in s, s)
    check("and says non-Docker Windows work IS reachable",
          "NON-Docker" in s or "non-Docker" in s, s)

    lin = cap.HostProfile(system = "Linux", hip = "7.2.1", gpu_count = 1)
    lin.capabilities = cap.capabilities_for(lin)
    s = cap.untested_section(lin, ["windows"])
    check("a Linux job still reports `windows` as a gap for ITSELF",
          "**windows**" in s, s)
    check("but no longer claims the POOL has no Windows",
          "this runner is Linux" not in s, s)
    check("and names the selector that reaches them",
          "self-hosted, Windows, strix-halo, devlab-dispatch" in s, s)
    check("and the shell they need",
          "shell: powershell" in s, s)

    # A docker-capable Windows host is not something this pool has, but the rule
    # must be a rule and not a constant, or it stops describing whatever runs next.
    dock = cap.HostProfile(system = "Windows")
    dock.docker_cli = True
    check("the rule is computed, not hardcoded to False",
          cap.capabilities_for(dock)["windows_docker"] is True)


def test_windows_lint_rules_fire() -> None:
    print("\nThe Windows shell traps are caught before a run is spent")
    lint = _load(ROOT / "lib" / "lint_workflow.py")

    def codes(shell, body):
        return [c for c, _, _ in lint.lint_windows("x", body, shell)]

    check("E100 on `shell: pwsh` (no PowerShell 7 on these boxes)",
          "E100" in codes("pwsh", "Write-Host hi"))
    check("E100 on `shell: bash` (no bash either)",
          "E100" in codes("bash", "Write-Host hi"))
    check("E100 on no shell at all (the Actions default is pwsh)",
          "E100" in codes(None, "Write-Host hi"))
    check("E100 silent on `shell: powershell`",
          "E100" not in codes("powershell", "Write-Host hi"))

    check("E101 on docker in a Windows job",
          "E101" in codes("powershell", "docker pull rocm/dev"))
    check("E102 on the Linux preamble in a Windows job",
          "E102" in codes("powershell", ". amd_ci/lib/preamble.sh j"))
    check("W103 (a warning, not an error) on branching on RUNNER_OS",
          "W103" in codes("powershell", 'if ($env:RUNNER_OS -eq "Windows") { }'))
    check("E104 on a bash-style $RUNNER_TEMP inside PowerShell",
          "E104" in codes("powershell", 'New-Item -Path "$RUNNER_TEMP\\w"'))
    check("E104 silent on the PowerShell form",
          "E104" not in codes("powershell", 'New-Item -Path "$env:RUNNER_TEMP\\w"'))
    check("W104 on Out-File into GITHUB_ENV (BOM on PowerShell 5.1)",
          "W104" in codes("powershell",
                          '"a=1" | Out-File -FilePath $env:GITHUB_ENV -Encoding utf8 -Append'))

    # A selector with no OS label used to be merely redundant; both OSes answer now.
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "wf.yml"
        p.write_text("on: {push: {branches: [x]}}\njobs:\n"
                     "  j:\n    runs-on: [self-hosted, strix-halo, devlab-dispatch]\n"
                     "    steps:\n      - run: echo hi\n")
        check("E106 on a strix-halo selector with no OS label",
              any(c == "E106" for c, _, _ in lint.lint_workflow(p)))

    # A bash rule aimed at a PowerShell block is worse than no rule: it is a
    # finding that cannot be fixed, and a linter people ignore catches nothing.
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "wf.yml"
        p.write_text("on: {push: {branches: [x]}}\njobs:\n"
                     "  j:\n    runs-on: [self-hosted, Windows, strix-halo, devlab-dispatch]\n"
                     "    defaults:\n      run:\n        shell: powershell\n"
                     "    steps:\n      - run: |\n"
                     '          $rc = 1\n          if ($rc -ne 0) { exit $rc }\n')
        got = [c for c, _, _ in lint.lint_workflow(p)]
        check("no bash syntax error is reported for a PowerShell block",
              "E000" not in got, str(got))
        check("and the job-level `defaults.run.shell` counts as declaring the shell",
              "E100" not in got, str(got))

    check("the shipped Windows template lints clean",
          not lint.lint_workflow(ROOT / "templates" / "workflow_windows.yml"),
          str(lint.lint_workflow(ROOT / "templates" / "workflow_windows.yml")))


def test_a_dead_label_is_an_error_not_a_wait() -> None:
    print("\nA selector no runner can satisfy is a lint error, not a queue")
    lint = _load(ROOT / "lib" / "lint_workflow.py")
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "wf.yml"
        p.write_text("on: {push: {branches: [x]}}\njobs:\n"
                     "  j:\n    runs-on: [self-hosted, Linux, strix-halo, ephemeral]\n"
                     "    steps:\n      - run: echo hi\n", encoding = "utf-8")
        check("E107 on a strix-halo selector carrying `ephemeral`",
              any(c == "E107" for c, _, _ in lint.lint_workflow(p)))
        p.write_text("on: {push: {branches: [x]}}\njobs:\n"
                     "  j:\n    runs-on: [self-hosted, Linux, strix-halo, devlab-dispatch]\n"
                     "    steps:\n      - run: echo hi\n", encoding = "utf-8")
        check("E107 silent on `devlab-dispatch`",
              not any(c == "E107" for c, _, _ in lint.lint_workflow(p)))


def test_a_tuple_verdict_is_read_for_its_bool() -> None:
    print("\nA (bool, reason) criterion result is not truthy just for being a tuple")
    diff = _load(ROOT / "lib" / "differential.py")

    class Crit:
        MODE = "differential"
        base_shows_defect = staticmethod(lambda o: (o.get("broken", False), "base"))
        head_is_fixed = staticmethod(
            lambda o: (not o.get("broken", False), "still broken" if o.get("broken") else "clean"))

    v, _ = diff._decide(Crit, {"base": {"broken": True}, "head": {"broken": True}}, [])
    check("a head that still shows the defect is FIX_INCOMPLETE", v == "FIX_INCOMPLETE", f"got {v}")
    v, _ = diff._decide(Crit, {"base": {"broken": True}, "head": {"broken": False}}, [])
    check("a head that clears it is CONFIRMED", v == "CONFIRMED", f"got {v}")
    v, _ = diff._decide(Crit, {"base": {"broken": False}, "head": {"broken": False}}, [])
    check("a base without the defect is VOID even as a tuple", v == "VOID", f"got {v}")


def test_a_verdict_can_be_redecided_without_the_probes() -> None:
    print("\nA finished run's observations can be re-decided offline")
    red = _load(ROOT / "lib" / "redecide.py")
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        (d / "observations.json").write_text(json.dumps(
            {"base": {"broken": True}, "head": {"broken": True}}), encoding = "utf-8")
        crit = d / "crit.py"
        crit.write_text(
            'MODE = "differential"\n'
            'def base_shows_defect(o): return (o.get("broken", False), "b")\n'
            'def head_is_fixed(o): return (not o.get("broken", False), "h")\n'
            'def gates(o): return [("both probed", "base" in o and "head" in o, "ok")]\n',
            encoding = "utf-8")
        v, _ = red.redecide(d, crit, "t")
        check("the re-decided verdict is the corrected one", v == "FIX_INCOMPLETE", f"got {v}")
        out = (d / "VERDICT_redecided.md").read_text(encoding = "utf-8")
        check("it is written beside the original, marked as offline",
              "re-decided offline" in out and "FIX_INCOMPLETE" in out, out)
        check("the original VERDICT.md is not touched", not (d / "VERDICT.md").exists())


def test_windows_arch_comes_from_the_video_controller() -> None:
    print("\nOn Windows the gfx target is read from the video controller name")
    cap = _load(ROOT / "lib" / "capability.py")
    names = ["AMD Radeon(TM) 8060S Graphics", "Microsoft Basic Display Adapter"]
    check("8060S maps to gfx1151 and the unknown adapter maps to nothing",
          cap.archs_from_windows_video_controllers(names) == ["gfx1151"],
          str(cap.archs_from_windows_video_controllers(names)))
    check("an unknown part is not guessed", cap.archs_from_windows_video_controllers(["RTX 4090"]) == [])
    if sys.platform != "win32":
        check("the controller query is a no-op off Windows", cap.windows_video_controllers() == [])


def test_toolkit_text_io_names_its_encoding() -> None:
    print("\nEvery text read and write in the toolkit names its encoding")
    # cp1252 is the Windows default; a UTF-8 prompt read through it is mojibake.
    import ast
    offenders: list[str] = []
    for path in [*(ROOT / "lib").glob("*.py"), *(ROOT / "probes").glob("*.py"),
                 *(ROOT / "criteria").glob("*.py"), ROOT / "scaffold.py"]:
        for node in ast.walk(ast.parse(path.read_text(encoding = "utf-8"))):
            if not isinstance(node, ast.Call):
                continue
            f = node.func
            name = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", "")
            if name not in ("read_text", "write_text", "open"):
                continue
            if isinstance(f, ast.Attribute) and getattr(f.value, "id", "") in ("tarfile", "zipfile"):
                continue  # archive members are bytes
            if any(k.arg == "encoding" for k in node.keywords):
                continue
            if name == "open":
                mode = node.args[1] if len(node.args) > 1 else None
                for k in node.keywords:
                    if k.arg == "mode":
                        mode = k.value
                if isinstance(mode, ast.Constant) and "b" in str(mode.value):
                    continue  # bytes need no encoding
            offenders.append(f"{path.relative_to(ROOT)}:{node.lineno}")
    check("no unqualified text I/O under lib/, probes/, criteria/ or scaffold.py",
          not offenders, ", ".join(offenders))


def test_scaffold_windows_emits_the_measured_selector() -> None:
    print("\n--windows emits the selector and shell that actually match")
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "ci"
        r = subprocess.run([sys.executable, str(ROOT / "scaffold.py"), "--pr", "1",
                            "--out", str(out), "--branch", "b", "--windows",
                            "--tests", "tests/test_x.py"], capture_output = True, text = True)
        check("scaffolding succeeds", r.returncode == 0, r.stdout + r.stderr)
        wf = out / ".github" / "workflows" / "b.yml"
        text = wf.read_text() if wf.is_file() else ""
        check("the Windows selector is emitted",
              "[self-hosted, Windows, strix-halo, devlab-dispatch]" in text, text[:200])
        check("with shell: powershell", "shell: powershell" in text, text[:200])
        check("and the PowerShell preamble, not the bash one",
              "preamble.ps1" in text and "preamble.sh" not in text)
        # The text check alone passed in workspaces whose deploy dropped the file itself.
        check("and that preamble ships on the branch",
              (out / "amd_ci" / "lib" / "preamble.ps1").is_file())
        # A stalled Windows job and a busy pool look identical from the run list.
        check("a linux-control job ships with it", "linux-control:" in text)
        check("differing only in the OS label",
              "[self-hosted, Linux, strix-halo, devlab-dispatch]" in text)

        # Silently ignoring a Linux-only flag is how --spoof-devices once did
        # nothing while the workflow linted clean.
        bad = subprocess.run([sys.executable, str(ROOT / "scaffold.py"), "--pr", "1",
                              "--out", str(Path(td) / "ci2"), "--windows",
                              "--spoof-devices", "1"], capture_output = True, text = True)
        check("--spoof-devices with --windows is refused, not ignored",
              bad.returncode != 0, bad.stdout + bad.stderr)
        check("and says why there is no Windows equivalent",
              "LD_PRELOAD" in (bad.stdout + bad.stderr), bad.stdout + bad.stderr)


def test_nvidia_identity_reaches_the_vendor_branches() -> None:
    print("\nThe NVIDIA identity spoof flips torch and nvidia-smi, and nothing else")
    ni = _load(ROOT / "lib" / "nvidia_identity.py")
    with tempfile.TemporaryDirectory() as td:
        d = ni.build(Path(td) / "nv", name = "NVIDIA GeForce RTX 4090", capability = "8.9",
                     vram_mib = 24564, cuda = "12.8")
        env = ni.env_for(d, base = {k: v for k, v in __import__("os").environ.items()
                                    if k != "AMD_CI_SPOOFED_VENDOR"})
        check("env_for sets the marker capability.py reads",
              env.get("AMD_CI_SPOOFED_VENDOR") == "nvidia")
        check("and prepends the spoof dir to PYTHONPATH and PATH",
              env["PYTHONPATH"].split(__import__("os").pathsep)[0] == str(d)
              and env["PATH"].split(__import__("os").pathsep)[0] == str(d))

        # Windows shims, textually: this host may not be Windows.
        cmd = (d / "nvidia-smi.cmd").read_bytes()
        check("the .cmd shim forwards every argument to the fake, CRLF endings",
              b"%~dp0nvidia_smi_fake.py" in cmd and b"%*" in cmd and b"\r\n" in cmd
              and b"exit /b %ERRORLEVEL%" in cmd, repr(cmd))
        check("and a .bat twin exists", (d / "nvidia-smi.bat").read_bytes() == cmd)

        if sys.platform != "win32":
            def smi(*a):
                return subprocess.run([str(d / "nvidia-smi"), *a], capture_output = True,
                                      text = True, env = env)
            r = smi("-L")
            check("nvidia-smi -L names the spoofed card",
                  r.returncode == 0 and r.stdout.startswith("GPU 0: NVIDIA GeForce RTX 4090"), r.stdout + r.stderr)
            r = smi("--query-gpu=name,memory.total,memory.free,compute_cap,driver_version",
                    "--format=csv,noheader,nounits")
            f = [x.strip() for x in r.stdout.strip().split(",")]
            check("csv,noheader,nounits parses as the usual numbers",
                  r.returncode == 0 and f[0] == "NVIDIA GeForce RTX 4090" and f[1] == "24564"
                  and int(f[2]) < 24564 and f[3] == "8.9", r.stdout + r.stderr)
            r = smi("--query-gpu=memory.used", "--format=csv")
            check("a header and units unless asked otherwise",
                  r.stdout.splitlines()[:2] == ["memory.used [MiB]", "1 MiB"], r.stdout)
            r = smi("-q")
            check("an unspoofed flag fails loudly instead of answering empty",
                  r.returncode == 2 and "-q" in r.stderr, r.stdout + r.stderr)
            r = smi("--query-gpu=temperature.gpu", "--format=csv")
            check("so does an unspoofed field", r.returncode == 2, r.stdout + r.stderr)

        code = ("import json, torch\n"
                "print(json.dumps({'hip': torch.version.hip, 'cuda': torch.version.cuda,\n"
                "  'real_hip_stashed': hasattr(torch.version, '_amd_ci_real_hip'),\n"
                "  'name': torch.cuda.get_device_name(0), 'cap': list(torch.cuda.get_device_capability()),\n"
                "  'props': [torch.cuda.get_device_properties(0).name, torch.cuda.get_device_properties(0).major],\n"
                "  'n': torch.cuda.device_count()}))\n")
        r = subprocess.run([sys.executable, "-c", code], capture_output = True, text = True, env = env)
        if r.returncode != 0 and "No module named 'torch'" in r.stderr:
            print("  skip torch hook (no torch in this interpreter)")
        else:
            o = json.loads(r.stdout.strip().splitlines()[-1]) if r.returncode == 0 else {}
            check("import torch is patched by the post-import hook",
                  o.get("hip") is None and o.get("cuda") == "12.8" and o.get("real_hip_stashed"), r.stdout + r.stderr)
            check("device name, capability and properties read as the NVIDIA card",
                  o.get("name") == "NVIDIA GeForce RTX 4090" and o.get("cap") == [8, 9]
                  and o.get("props") == ["NVIDIA GeForce RTX 4090", 8], str(o))
            plain = subprocess.run([sys.executable, "-c", code], capture_output = True, text = True)
            n = json.loads(plain.stdout.strip().splitlines()[-1]).get("n") if plain.returncode == 0 else None
            check("device_count stays real", o.get("n") == n, f"{o.get('n')} vs {n}")


def test_spoofed_vendor_cannot_satisfy_nvidia() -> None:
    print("\nA spoofed NVIDIA identity never counts as NVIDIA hardware")
    cap = _load(ROOT / "lib" / "capability.py")
    # What detect() records under the spoof: the STASHED real hip, since torch.version
    # itself now says CUDA. Even if a caller hands in the fabricated values, the marker
    # alone must keep nvidia False.
    for hip, cuda in (("7.2.1", None), (None, "12.8")):
        prof = cap.HostProfile(system = "Windows", hip = hip, cuda = cuda, gpu_count = 1)
        prof.spoofed_vendor = "nvidia"
        prof.capabilities = cap.capabilities_for(prof)
        section = cap.untested_section(prof, ["nvidia"])
        check(f"nvidia stays UNMET (hip={hip}, cuda={cuda})", prof.capabilities["nvidia"] is False)
        check("the verdict names the fabrication and what it cannot show",
              "FABRICATED" in section and "flash-attn" in section and "- **nvidia**" in section, section[:300])
    real = cap.HostProfile(system = "Linux", cuda = "12.8", gpu_count = 1)
    check("a real CUDA host still satisfies nvidia (the rule is not just off)",
          cap.capabilities_for(real)["nvidia"] is True)


def test_spoof_nvidia_lands_before_differential_on_both_templates() -> None:
    print("\n--spoof-nvidia lands after the gate and before Differential, Linux and Windows")
    for extra, job in (([], "  gpu:"), (["--windows"], "  windows:")):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "ci"
            r = subprocess.run([sys.executable, str(ROOT / "scaffold.py"), "--pr", "1", "--out", str(out),
                                "--branch", "b", "--spoof-nvidia", "--tests", "tests/test_x.py", *extra],
                               capture_output = True, text = True)
            wf = out / ".github" / "workflows" / "b.yml"
            text = wf.read_text(encoding = "utf-8") if wf.is_file() else ""
            label = "windows" if extra else "linux"
            check(f"{label}: scaffolds and lints clean", r.returncode == 0, (r.stdout + r.stderr)[-300:])
            body = text.partition(job)[2]
            i = body.find("Present the GPU as NVIDIA")
            check(f"{label}: the step is in the measuring job, before Differential",
                  i != -1 and i < body.find("name: Differential"), body[:200])
            gate = body.find("gate.py")
            check(f"{label}: and after the gate, which measures the real host", -1 < gate < i)
            if extra:
                check("windows: PowerShell syntax, not bash",
                      "$env:AMD_CI_PY" in body[i:i + 400] and "set -euo" not in body[i:i + 400])



def test_a_dropped_clone_is_retried_from_scratch() -> None:
    print("\nA runner network drop during the upstream clone is retried, not the end of the run")
    states = _load(ROOT / "lib" / "states.py")
    calls = []

    def fake_run(cmd, capture_output = True, text = True):
        dest = Path(cmd[-1])
        calls.append(dest.exists())
        dest.mkdir(parents = True, exist_ok = True)          # a partial clone left behind
        ok = len(calls) == 3
        return subprocess.CompletedProcess(cmd, 0 if ok else 128, "", "" if ok else "fatal: early EOF")

    real_run, real_sleep = states.subprocess.run, states.time.sleep
    states.subprocess.run, states.time.sleep = fake_run, lambda s: None
    try:
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "repo"
            got = states.clone("https://example.invalid/r.git", dest)
            check("the third attempt's clone is returned", got == dest and dest.exists())
            check("each retry starts from an empty destination", calls == [False, False, False], str(calls))
            calls.clear()
            try:
                states.clone("https://example.invalid/r.git", Path(tmp) / "other", attempts = 2)
                check("giving up raises", False)
            except SystemExit as e:
                check("giving up names the attempts and the git error", "2 attempts" in str(e) and "early EOF" in str(e), str(e))
    finally:
        states.subprocess.run, states.time.sleep = real_run, real_sleep

def test_scaffold_targets_another_repo_without_studio() -> None:
    print("\n--repo points states.py at another repo; --no-studio drops the Studio install")
    import subprocess, tempfile
    for extra, label in (([], "linux"), (["--windows"], "windows")):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "ci"
            flags = ["--no-studio", "--no-suites"] if not extra else []
            r = subprocess.run([sys.executable, str(ROOT / "scaffold.py"), "--pr", "7", "--out", str(out),
                                "--branch", "b", "--repo", "https://github.com/unslothai/llama.cpp", *extra, *flags,
                                "--probe", "amd_ci/probes/llama_rocm_kpack_probe.py",
                                "--criteria", "amd_ci/criteria/rocm_kpack_embed.py"],
                               capture_output = True, text = True)
            wf = out / ".github" / "workflows" / "b.yml"
            text = wf.read_text(encoding = "utf-8") if wf.is_file() else ""
            check(f"{label}: scaffold succeeds", r.returncode == 0, (r.stdout + r.stderr)[-300:])
            check(f"{label}: UPSTREAM is the --repo", 'UPSTREAM: "https://github.com/unslothai/llama.cpp"' in text)
            if not extra:
                check("linux --no-studio: no install.sh", "install.sh" not in text)
                check("linux --no-studio: AMD_CI_PY is set before Differential",
                      0 <= text.find("AMD_CI_PY=") < text.find("- name: Differential"))
    with tempfile.TemporaryDirectory() as td:
        r = subprocess.run([sys.executable, str(ROOT / "scaffold.py"), "--pr", "7", "--out", str(Path(td) / "ci"),
                            "--windows", "--no-studio"], capture_output = True, text = True)
        check("--no-studio with --windows is refused", r.returncode != 0)
    scaffold = _load(ROOT / "scaffold.py")
    for given, want in (("unslothai/unsloth-zoo", "https://github.com/unslothai/unsloth-zoo"),
                        ("https://github.com/unslothai/llama.cpp", "https://github.com/unslothai/llama.cpp"),
                        ("git@github.com:unslothai/unsloth.git", "git@github.com:unslothai/unsloth.git")):
        check(f"--repo {given} clones {want}", scaffold._upstream_url(given) == want, scaffold._upstream_url(given))
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "ci"
        r = subprocess.run([sys.executable, str(ROOT / "scaffold.py"), "--pr", "7", "--out", str(out), "--branch", "b",
                            "--repo", "unslothai/unsloth-zoo", "--no-studio", "--no-suites"],
                           capture_output = True, text = True)
        wf = out / ".github" / "workflows" / "b.yml"
        text = wf.read_text(encoding = "utf-8") if wf.is_file() else ""
        check("--repo owner/name: UPSTREAM is the full URL",
              r.returncode == 0 and 'UPSTREAM: "https://github.com/unslothai/unsloth-zoo"' in text,
              (r.stdout + r.stderr)[-300:])


def test_states_follow_the_default_branch() -> None:
    print("\nstates.py compares against origin's default branch, not a hardcoded main")
    import subprocess, tempfile
    states = _load(ROOT / "lib" / "states.py")
    with tempfile.TemporaryDirectory() as td:
        up, cl = Path(td) / "up", Path(td) / "cl"
        g = lambda d, *a: subprocess.run(["git", "-c", "user.email=t@t", "-c", "user.name=t", *a], cwd = d,
                                         capture_output = True, text = True, check = True)
        up.mkdir()
        g(up, "init", "-q", "-b", "master")
        (up / "f").write_text("x", encoding = "utf-8")
        g(up, "add", "f")
        g(up, "commit", "-q", "-m", "c")
        g(Path(td), "clone", "-q", str(up), str(cl))
        check("a master-default clone resolves origin/master", states.default_branch(cl) == "origin/master",
              states.default_branch(cl))



def test_merged_states_pick_the_commit_that_landed_the_pr() -> None:
    print("\nstates.py --merged: base is the parent of the commit that landed #N, not of a later PR naming it")
    import subprocess, tempfile
    states = _load(ROOT / "lib" / "states.py")
    with tempfile.TemporaryDirectory() as td:
        up, cl = Path(td) / "up", Path(td) / "cl"
        g = lambda d, *a: subprocess.run(["git", "-c", "user.email=t@t", "-c", "user.name=t", *a], cwd = d,
                                         capture_output = True, text = True, check = True).stdout.strip()
        up.mkdir()
        g(up, "init", "-q", "-b", "main")
        for i, msg in enumerate(["before", "Studio: the change (#105)",
                                 "Follow-ups (#107)\n\nFixes for #105.\n\n1. A fix (#105).",
                                 "Unrelated (#1050)", "Revert \"Studio: the change (#105)\" (#108)"]):
            (up / "f").write_text(str(i), encoding = "utf-8")
            g(up, "add", "f")
            g(up, "commit", "-q", "-m", msg)
        g(Path(td), "clone", "-q", str(up), str(cl))
        subjects = dict(reversed(line.split(" ", 1)) for line in g(cl, "log", "origin/main", "--format=%H %s").splitlines())
        sha = subjects.__getitem__
        landed, before = sha("Studio: the change (#105)"), sha("before")
        got = states.merged_pr_states(cl, 105)
        check("--merged #105: head is the commit that landed it", got.get("head") == landed, got)
        check("--merged #105: base is that commit's parent, which lacks #105", got.get("base") == before, got)
        try:
            states.merged_pr_states(cl, 106)
            missing = "no error"
        except SystemExit as e:
            missing = str(e)
        check("--merged for a PR that never landed refuses", "cannot find" in missing, missing)
        # an open PR scaffolded with --merged: its head ref exists and main lacks it -> base / head
        g(up, "checkout", "-q", "-b", "pr")
        (up / "f").write_text("open", encoding = "utf-8")
        g(up, "commit", "-q", "-am", "open change")
        g(up, "update-ref", "refs/pull/109/head", "HEAD")
        g(up, "checkout", "-q", "main")
        got = states.merged_pr_states(cl, 109)
        check("--merged for a still open PR falls back to base / head",
              got.get("_unmerged") == "1" and got.get("head") == g(up, "rev-parse", "refs/pull/109/head")
              and got.get("base") == g(up, "rev-parse", "main"), got)

def test_rocm_kpack_criteria_need_a_real_gpu_and_a_real_crash() -> None:
    print("\nrocm_kpack_embed: VOID without a base crash, INCONCLUSIVE without a ROCm device")
    import copy
    diff = _load(ROOT / "lib" / "differential.py")
    crit = _load(ROOT / "criteria" / "rocm_kpack_embed.py")
    ok_case = lambda n: {"case": n, "status": 200, "server_alive_after": True, "finite": True, "seconds": 1}
    names = ["short_1x20tok", "mid_1x73tok", "long_1x500tok", "long_64x500tok"]
    good = {"cases": [ok_case(n) for n in names], "rocm_devices": 1, "rocm_model_buffer": True, "exit_code": 0}
    crashed = dict(good, cases = [ok_case(names[0]), {"case": names[1], "status": "EXC", "server_alive_after": False}],
                   exit_code = -6)
    cpu = {"cases": [ok_case(n) for n in names], "rocm_devices": 0, "rocm_model_buffer": False, "exit_code": 0}
    state = lambda gpu, present, cos: {"_probe_rc": 0, "packaging_step_present": present,
                                       "configs": {"gfx1151": {"gpu": gpu, "cpu": cpu, "gpu_vs_cpu_min_cos": cos}}}
    obs = {"base": state(crashed, False, None), "head": state(good, True, 0.9999)}
    v, _ = diff._decide(crit, obs, crit.gates(obs))
    check("crash at base, clean head = CONFIRMED", v == "CONFIRMED", v)
    obs2 = {"base": state(good, False, 0.9999), "head": state(good, True, 0.9999)}
    v, _ = diff._decide(crit, obs2, crit.gates(obs2))
    check("no crash at base = VOID", v == "VOID", v)
    obs3 = copy.deepcopy(obs)
    for st in obs3.values():
        st["configs"]["gfx1151"]["gpu"]["rocm_devices"] = 0
    v, _ = diff._decide(crit, obs3, crit.gates(obs3))
    check("no ROCm device = INCONCLUSIVE", v == "INCONCLUSIVE", v)
    obs4 = {"base": state(crashed, False, None), "head": state(good, True, 0.98)}
    v, _ = diff._decide(crit, obs4, crit.gates(obs4))
    check("head vectors off the CPU's = FIX_INCOMPLETE", v == "FIX_INCOMPLETE", v)


def test_shared_gpu_drops_the_group_and_declares_the_gap() -> None:
    print("\n--shared-gpu: no shared group, the gap is declared, timing is refused")
    lint = _load(ROOT / "lib" / "lint_workflow.py")
    cap = _load(ROOT / "lib" / "capability.py")
    with tempfile.TemporaryDirectory() as td:
        base = [sys.executable, str(ROOT / "scaffold.py"), "--pr", "1", "--no-suites"]
        r = subprocess.run(base + ["--out", str(Path(td) / "s"), "--shared-gpu"],
                           capture_output = True, text = True)
        check("--shared-gpu scaffolds and lints clean", r.returncode == 0, r.stdout + r.stderr)
        wf = next((Path(td) / "s" / ".github" / "workflows").glob("*.yml"))
        text = wf.read_text(encoding = "utf-8")
        gpu = text.partition("  gpu:")[2]
        check("the gpu job has no concurrency group", "concurrency:" not in gpu, gpu[:400])
        check("and declares AMD_CI_SHARED_GPU=1", 'AMD_CI_SHARED_GPU: "1"' in gpu, gpu[:400])
        check("and is no longer named exclusive", "(exclusive)" not in gpu and "shared GPU" in gpu)
        codes = [c for c, _, _ in lint.lint_workflow(wf)]
        check("W101 stays silent for a declared shared job", "W101" not in codes, str(codes))

        ex = subprocess.run(base + ["--out", str(Path(td) / "e")], capture_output = True, text = True)
        ex_gpu = next((Path(td) / "e" / ".github" / "workflows").glob("*.yml")).read_text(
            encoding = "utf-8").partition("  gpu:")[2]
        check("without the flag the exclusive group is still emitted",
              ex.returncode == 0 and "group: amd-ci-gfx1151-gpu" in ex_gpu, ex.stdout + ex.stderr)

        for extra, why in ((["--criteria", "amd_ci/criteria/train_perf_no_regression.py"], "timing criteria"),
                           (["--probe", "amd_ci/probes/train_perf_probe.py"], "timing probe"),
                           (["--windows"], "--windows"), (["--no-gpu"], "--no-gpu")):
            bad = subprocess.run(base + ["--out", str(Path(td) / "b"), "--shared-gpu"] + extra,
                                 capture_output = True, text = True)
            check(f"--shared-gpu with {why} is refused", bad.returncode != 0, bad.stdout + bad.stderr)

        # A hand-edited shared job that runs a timing probe is an error, not a warning.
        timed = text.replace("--probe amd_ci/probes/pytest_probe.py",
                             "--probe amd_ci/probes/train_perf_probe.py")
        tw = Path(td) / "timed.yml"
        tw.write_text(timed, encoding = "utf-8")
        check("E108: a shared job running a timing probe",
              "E108" in [c for c, _, _ in lint.lint_workflow(tw)])
        check("E108 silent for the correctness probe", "E108" not in codes, str(codes))

    shared = cap.HostProfile(system = "Linux", hip = "7.2.1", gpu_count = 1, shared_gpu = True)
    shared.capabilities = cap.capabilities_for(shared)
    section = cap.untested_section(shared, ["rocm"])
    check("a shared run never satisfies exclusive_gpu", shared.capabilities["exclusive_gpu"] is False)
    check("and the verdict says the GPU was shared, unasked", "SHARED" in section, section[:200])
    alone = cap.HostProfile(system = "Linux", hip = "7.2.1", gpu_count = 1)
    alone.capabilities = cap.capabilities_for(alone)
    check("an exclusive run satisfies exclusive_gpu", alone.capabilities["exclusive_gpu"] is True)
    check("and says nothing about sharing", "SHARED" not in cap.untested_section(alone, ["rocm"]))


def test_push_queue_frees_the_slots_of_finished_jobs() -> None:
    print("\npush_queue: a finished job of a running ticket gives its slot back")
    import yaml  # noqa: PLC0415
    q = _load(ROOT / "push_queue.py")
    new = time.time()
    two = lambda i, **kw: {"id": i, "branch": i, "mode": "shared", "state": "running", "os": "linux", "created": new,  # noqa: E731
                           "run_id": 7, "pushed_at": 1.0, "slots_by_os": {"linux": 2}, "control_jobs": 0,
                           "job_names": {"linux": ["GPU", "suites"]}, **kw}
    lin = {"id": "l", "branch": "l", "mode": "shared", "state": "waiting", "os": "linux", "created": new}
    caps = {"linux": 4, "windows": 14}
    listing = [{"name": "suites", "status": "completed"}, {"name": "GPU", "status": "in_progress"}]
    fin = {"run": 7, "slots": q.finished_slots(two("a"), listing)}
    pair = lambda **kw: [two("a", **kw), two("b", **kw), lin]  # noqa: E731
    check("only the finished job is counted", fin["slots"] == {"linux": 1}, str(fin))
    check("two running two-job branches fill a cap of 4", q.plan(pair(), caps) == [])
    check("with one job of each finished the next ticket goes", q.plan(pair(finished = fin), caps) == ["l"])
    check("the count of an earlier run says nothing about this one", q.plan(pair(finished = {**fin, "run": 6}), caps) == [])
    check("nor does it once the ticket is pushed again", q.plan(pair(finished = fin, state = "pushed"), caps) == [])
    check("a job not listed yet keeps its slot", q.finished_slots(two("a"), listing[1:]) == {})
    check("never more than the ticket holds", q.finished_slots(two("a"), listing[:1] * 3) == {"linux": 2})
    check("a job listed twice is one job", q.finished_slots(two("a"), [dict(listing[0], databaseId = 5)] * 2) == {"linux": 1})
    twins = {"linux": ["leg ${{ matrix.os }}"], "windows": ["leg ${{ matrix.os }}"]}
    check("a name that fits both OSes frees nothing",
          q.finished_slots(two("a", job_names = twins), [{"name": "leg x", "status": "completed"}]) == {})
    with tempfile.TemporaryDirectory() as td:
        wf = Path(td) / ".github" / "workflows"
        wf.mkdir(parents = True)
        (wf / "x.yml").write_text(yaml.safe_dump({"jobs": {
            "m": {"name": "cells", "runs-on": ["self-hosted", "Linux"], "strategy": {"matrix": {"k": [1, 2]}}},
            "linux-control": {"runs-on": ["self-hosted", "Linux"]},
            "w": {"runs-on": ["self-hosted", "Windows"]}, "u": {"runs-on": "ubuntu-latest"}}}), encoding = "utf-8")
        got = q.slot_job_names(Path(td))
        check("names per OS, matrix legs by prefix, control and hosted jobs apart",
              got == {"linux": ["cells${{ matrix }}"], "windows": ["w"], "other": ["linux-control", "u"]}, str(got))
        m = {"os": "windows", "slots_by_os": q.slots_by_os(Path(td), "windows"), "control_jobs": 1, "job_names": got}
        check("a finished control job, never counted, frees no slot of a real Linux job", q.finished_slots(m, [
            {"name": "linux-control", "status": "completed"}, {"name": "cells (1)", "status": "queued"}]) == {})
        check("matrix legs are counted one by one", q.finished_slots(m, [
            {"name": "cells (1)", "status": "completed"}, {"name": "cells (2)", "status": "queued"}]) == {"linux": 1})

    # Through tick(): the jobs are read only while a ticket waits, and not again once one job is left.
    for waiting, want_reads, want_push in ((True, ["7", "8"], ["l"]), (False, [], [])):
        with tempfile.TemporaryDirectory() as td:
            old, os.environ["AMD_CI_QUEUE_DIR"] = os.environ.get("AMD_CI_QUEUE_DIR"), td
            try:
                with q.locked_state() as st:
                    st["tickets"] = [two("a"), two("b", run_id = 8), *([dict(lin)] if waiting else [])]
                reads, pushed = [], []
                rows = {b: [{"databaseId": r, "status": "in_progress", "createdAt": "2099-01-01T00:00:00Z"}]
                        for b, r in (("a", 7), ("b", 8))}
                q.branch_runs = lambda branches: {b: rows[b] for b in branches if b in rows}
                q.run_jobs = lambda r: reads.append(str(r)) or listing
                q.retry_cancels = lambda *a, **k: []
                q._rest_latest_run = lambda *a: None

                def fake_push(t):
                    pushed.append(t["id"])
                    t.update(state = "pushed", pushed_at = time.time())
                    return True
                q.push = fake_push
                q.tick(caps, probe = lambda: (True, ""))
                q.FRESH_S = -1    # every run is due again
                q.tick(caps, probe = lambda: (True, ""))
            finally:
                q = _load(ROOT / "push_queue.py")
                os.environ.pop("AMD_CI_QUEUE_DIR") if old is None else os.environ.update(AMD_CI_QUEUE_DIR = old)
        check(f"tick with {'a' if waiting else 'no'} waiting ticket: reads {want_reads}, pushes {want_push}",
              reads == want_reads and pushed == want_push, f"{reads} {pushed}")

    # The last slot of a run whose hosted jobs go on: looked up every LAST_SLOT_S, and given back.
    with tempfile.TemporaryDirectory() as td:
        old, os.environ["AMD_CI_QUEUE_DIR"] = os.environ.get("AMD_CI_QUEUE_DIR"), td
        try:
            names = {"linux": ["GPU", "suites"], "other": ["hosted"]}
            with q.locked_state() as st:
                st["tickets"] = [two("a", job_names = names, finished = fin), dict(lin)]
            reads, now = [], [listing, [dict(j, status = "completed") for j in listing]]
            q.branch_runs = lambda branches: {"a": [{"databaseId": 7, "status": "in_progress", "createdAt": "2099-01-01T00:00:00Z"}]}
            q.run_jobs = lambda r: reads.append(r) or now[0]
            q.retry_cancels = lambda *a, **k: []
            q._rest_latest_run = lambda *a: None
            q.push = lambda t: False
            q.FRESH_S = -1

            def held():
                with q.locked_state() as st:
                    return q._held_slots(next(t for t in st["tickets"] if t["id"] == "a"))
            for _ in range(3):
                q.tick({"linux": 1}, probe = lambda: (True, ""))
            check("the last slot is looked up now and then", len(reads) == 1 and held() == {"linux": 1}, f"{reads} {held()}")
            now.pop(0)
            q.LAST_SLOT_S = 0
            for _ in range(3):
                q.tick({"linux": 1}, probe = lambda: (True, ""))
            check("and given back when its job has ended", len(reads) == 2 and held() == {"linux": 0}, f"{reads} {held()}")
        finally:
            q = _load(ROOT / "push_queue.py")
            os.environ.pop("AMD_CI_QUEUE_DIR") if old is None else os.environ.update(AMD_CI_QUEUE_DIR = old)


def test_push_queue_never_evicts_its_own_and_requeues_evictions() -> None:
    print("\npush_queue: one exclusive waiter at a time, shared capped per OS, evictions requeue first")
    q = _load(ROOT / "push_queue.py")
    T = lambda i, mode, state = "waiting", os_ = "linux", created = 0.0: {
        "id": i, "mode": mode, "state": state, "os": os_, "created": created}
    two = [T("a", "exclusive", created = 1), T("b", "exclusive", created = 2)]
    check("two exclusive waiters: only the oldest is pushed", q.plan(two) == ["a"], str(q.plan(two)))
    two[0]["state"] = "pushed"
    check("nothing more while ours waits in the GPU group", q.plan(two) == [], str(q.plan(two)))
    two[0]["state"] = "running"
    check("the next is pushed once the first is running", q.plan(two) == ["b"], str(q.plan(two)))

    shared = [T(f"s{i}", "shared", created = i) for i in range(5)] + [T("w", "shared", os_ = "windows", created = 9)]
    got = q.plan(shared, max_shared = 3)
    check("shared jobs are capped per OS", sorted(got) == ["s0", "s1", "s2", "w"], str(got))
    mixed = [T("e", "exclusive", state = "pushed", created = 0), T("s", "shared", created = 1)]
    check("a waiting exclusive job does not block shared ones", q.plan(mixed) == ["s"], str(q.plan(mixed)))

    t = T("x", "exclusive", state = "pushed")
    q.apply_run(t, {"databaseId": 1, "status": "completed", "conclusion": "cancelled"}, False)
    check("an eviction before any GPU step requeues the ticket", t["state"] == "waiting", str(t))
    late = [T("y", "exclusive", created = 0.5), t]
    check("and it goes to the FRONT of the queue", q.plan(late) == ["x"], str(q.plan(late)))
    u = T("z", "exclusive", state = "pushed")
    q.apply_run(u, {"databaseId": 2, "status": "completed", "conclusion": "cancelled"}, True)
    check("a run cancelled after GPU steps ran is finished, not requeued",
          u["state"] == "done" and u["conclusion"] == "cancelled", str(u))
    v = T("v", "shared", state = "pushed")
    q.apply_run(v, {"databaseId": 3, "status": "completed", "conclusion": "success"}, None)
    check("a completed run records its conclusion", v["state"] == "done" and v["conclusion"] == "success", str(v))

    with tempfile.TemporaryDirectory() as td:
        for flag, want in (([], "exclusive"), (["--shared-gpu"], "shared")):
            out = Path(td) / ("x" + "".join(flag))
            subprocess.run([sys.executable, str(ROOT / "scaffold.py"), "--pr", "1", "--no-suites",
                            "--out", str(out)] + flag, capture_output = True, text = True)
            check(f"workflow_traits reads {want} from a scaffolded branch",
                  q.workflow_traits(out) == (want, "linux"), str(q.workflow_traits(out)))
        win = Path(td) / "w"
        subprocess.run([sys.executable, str(ROOT / "scaffold.py"), "--pr", "1", "--windows", "--out", str(win)],
                       capture_output = True, text = True)
        check("and windows from a --windows branch", q.workflow_traits(win)[1] == "windows",
              str(q.workflow_traits(win)))



def test_push_queue_judges_the_gpu_job_not_the_run() -> None:
    print("\npush_queue: the GPU job (not the run) decides running / evicted; a failed push frees its slot")
    q = _load(ROOT / "push_queue.py")
    gname = "PR 12601 GPU measurement (exclusive)"
    T = lambda i, state = "pushed", created = 0.0: {
        "id": i, "mode": "exclusive", "state": state, "os": "linux", "created": created,
        "gpu_jobs": [gname], "branch": i, "dir": "/nonexistent/" + i}
    J = lambda name, status, conclusion = None, steps = 0: {
        "name": name, "status": status, "conclusion": conclusion,
        "steps": [{"conclusion": "success"}] * steps}
    suites = "PR 12601 suites, base vs head"
    # The default branch has a suites job outside the group, so the RUN is in_progress while the GPU
    # job still waits in amd-ci-gfx1151-gpu (seen live: run 39561093148, suites ran 9 steps, GPU 0).
    a, b = T("a", created = 1), T("b", "waiting", created = 2)
    q.apply_run(a, {"databaseId": 1, "status": "in_progress"}, None,
                [J(suites, "in_progress", steps = 3), J(gname, "queued")])
    check("suites running, GPU job still queued: the ticket stays pushed", a["state"] == "pushed", str(a))
    check("so our next exclusive branch is NOT pushed to evict it", q.plan([a, b]) == [], str(q.plan([a, b])))
    q.apply_run(a, {"databaseId": 1, "status": "in_progress"}, None,
                [J(suites, "in_progress", steps = 5), J(gname, "completed", "cancelled")])
    check("GPU job cancelled before a step, suites still running: requeued at once",
          a["state"] == "waiting" and a["priority"] == -1 and a["attempts"] == 1, str(a))
    c = T("c")
    q.apply_run(c, {"databaseId": 2, "status": "completed", "conclusion": "cancelled"}, None,
                [J(suites, "completed", "failure", steps = 9), J(gname, "completed", "cancelled")])
    check("the same eviction seen after the run finished is requeued too (was final: state was running)",
          c["state"] == "waiting", str(c))
    d = T("d")
    q.apply_run(d, {"databaseId": 3, "status": "in_progress"}, None,
                [J(suites, "in_progress", steps = 2), J(gname, "in_progress", steps = 1)])
    check("the GPU job started: running, and the next exclusive may go",
          d["state"] == "running" and q.plan([d, T("e", "waiting", created = 5)]) == ["e"], str(d))
    q.apply_run(d, {"databaseId": 3, "status": "completed", "conclusion": "success"}, None,
                [J(suites, "completed", "success", steps = 9), J(gname, "completed", "success", steps = 7)])
    check("and a finished run records its conclusion", d["state"] == "done" and d["conclusion"] == "success", str(d))
    f = T("f")
    q.apply_run(f, {"databaseId": 4, "status": "completed", "conclusion": "cancelled"}, None,
                [J(gname, "completed", "cancelled", steps = 4)])
    check("a GPU job cancelled after its steps ran is final", f["state"] == "done", str(f))

    # A failed push gives its slot to the next waiter in the same pass; three failures end it.
    g, h = T("g", "waiting", created = 1), T("h", "waiting", created = 2)
    pushed = []

    def fake_push(t):
        pushed.append(t["id"])
        if t["id"] == "g":
            t["push_failures"] = t.get("push_failures", 0) + 1
            if t["push_failures"] >= q.MAX_PUSH_FAILURES:
                t["state"] = "done"
            return False
        t["state"] = "pushed"
        return True
    q.dispatch([g, h], push_fn = fake_push)
    check("the oldest exclusive's push fails: the next one is pushed in the same pass",
          pushed == ["g", "h"] and h["state"] == "pushed", str(pushed))
    with tempfile.TemporaryDirectory() as td:
        gone = {"id": "x", "mode": "exclusive", "state": "waiting", "os": "linux", "created": 0,
                "branch": "x", "dir": str(Path(td) / "deleted")}
        check("a ticket whose dir is gone ends as push_failed, not waiting forever",
              q.push(gone) is False and gone["state"] == "done" and gone["conclusion"] == "push_failed", str(gone))

        for flag, want in (([], ["PR 1 GPU measurement (exclusive)"]), (["--shared-gpu"], [])):
            out = Path(td) / ("b" + "".join(flag))
            subprocess.run([sys.executable, str(ROOT / "scaffold.py"), "--pr", "1", "--out", str(out)] + flag,
                           capture_output = True, text = True)
            check(f"group_jobs names the GPU-group job{'s' if want else ' (none)'} of a "
                  f"{'--shared-gpu' if flag else 'default'} branch", q.group_jobs(out) == want, str(q.group_jobs(out)))

        os.environ["AMD_CI_QUEUE_DIR"] = str(Path(td) / "q")
        try:
            with q.tick_lock() as first, q.tick_lock() as second:
                check("one tick at a time, and a second ticker skips instead of waiting", first and not second,
                      f"{first} {second}")
            fake = Path(td) / "bin"
            fake.mkdir()
            (fake / "gh").write_text("#!/bin/sh\nsleep 30\n")
            (fake / "gh").chmod(0o755)
            path, q.GH_TIMEOUT_S = os.environ["PATH"], 1
            os.environ["PATH"] = f"{fake}:{path}"
            try:
                t0 = time.time()
                got = q._gh_json(["run", "list"])
                check("a hung gh times out instead of stalling the queue", got is None and time.time() - t0 < 10,
                      f"{got} {time.time() - t0:.1f}s")
            finally:
                os.environ["PATH"] = path
        finally:
            os.environ.pop("AMD_CI_QUEUE_DIR", None)


def test_patch_mode_renders_applies_and_refuses() -> None:
    print("\npatch mode: base = SHA, head = SHA + diff; unsafe or non-applying input refused loudly")
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        g = lambda d, *a: subprocess.run(["git", "-c", "user.email=t@t", "-c", "user.name=t", *a], cwd = d,
                                         capture_output = True, text = True, check = True).stdout.strip()
        up = td / "up"
        up.mkdir()
        g(up, "init", "-q", "-b", "main")
        (up / "f").write_text("a\n", encoding = "utf-8")
        g(up, "add", "f")
        g(up, "commit", "-q", "-m", "c")
        sha = g(up, "rev-parse", "HEAD")
        good, bad = td / "fix.diff", td / "bad.diff"
        good.write_text("--- a/f\n+++ b/f\n@@ -1 +1 @@\n-a\n+b\n", encoding = "utf-8")
        bad.write_text("--- a/f\n+++ b/f\n@@ -1 +1 @@\n-zzz\n+b\n", encoding = "utf-8")
        st = [sys.executable, str(ROOT / "lib" / "states.py"), "--repo", str(up), "--pr", "0", "--patch-base", sha]
        r = subprocess.run(st + ["--patch", str(good), "--root", str(td / "w1"), "--out", str(td / "s1.json")],
                           capture_output = True, text = True)
        doc = json.loads((td / "s1.json").read_text(encoding = "utf-8")) if r.returncode == 0 else {}
        c = doc.get("commits") or {}
        check("states: base is the SHA, head is a distinct commit carrying the diff",
              c.get("base") == sha and c.get("head") not in (None, sha)
              and (td / "w1" / "states" / "head" / "f").read_text(encoding = "utf-8") == "b\n"
              and (td / "w1" / "states" / "base" / "f").read_text(encoding = "utf-8") == "a\n"
              and len((doc.get("patch") or {}).get("sha256", "")) == 64, r.stdout + r.stderr)
        r = subprocess.run(st + ["--patch", str(bad), "--root", str(td / "w2"), "--out", str(td / "s2.json")],
                           capture_output = True, text = True)
        check("states: a patch that does not apply fails, no states.json",
              r.returncode != 0 and not (td / "s2.json").exists(), r.stderr[-200:])
        sc = [sys.executable, str(ROOT / "scaffold.py"), "--pr", "1", "--no-suites"]
        r = subprocess.run(sc + ["--out", str(td / "o1"), "--patch", str(good), "--patch-base", "a" * 40],
                           capture_output = True, text = True)
        wf = next((td / "o1" / ".github" / "workflows").glob("*.yml"), None) if r.returncode == 0 else None
        text = wf.read_text(encoding = "utf-8") if wf else ""
        check("scaffold: PATCH_BASE / PATCH_FILE rendered and the diff copied",
              f'PATCH_BASE: "{"a" * 40}"' in text and 'PATCH_FILE: "amd_ci/patches/fix.diff"' in text
              and (td / "o1" / "amd_ci" / "patches" / "fix.diff").is_file(), r.stdout[-300:] + r.stderr[-300:])
        spaced = td / "my fix.diff"
        spaced.write_text(good.read_text(encoding = "utf-8"), encoding = "utf-8")
        for name, extra in (("a non-SHA base", ["--patch", str(good), "--patch-base", 'abc" ; x']),
                            ("a file name with a space", ["--patch", str(spaced), "--patch-base", "a" * 40]),
                            ("--patch without --patch-base", ["--patch", str(good)]),
                            ("--patch with --merged", ["--patch", str(good), "--patch-base", "a" * 40, "--merged"])):
            r = subprocess.run(sc + ["--out", str(td / "o2"), *extra], capture_output = True, text = True)
            check(f"scaffold refuses {name}", r.returncode != 0 and not (td / "o2").exists(), r.stderr[-200:])


def test_push_queue_finishes_orphans_and_leaves_others_tickets_alone() -> None:
    print("\npush_queue: orphans finish instead of pushing late; another user's unreachable dir is skipped")
    q = _load(ROOT / "push_queue.py")
    now = 1_000_000.0
    h = 3600.0
    ts = [{"id": "old", "branch": "old", "state": "waiting", "created": now - (q.MAX_WAIT_H + 1) * h},
          {"id": "new", "branch": "new", "state": "waiting", "created": now - h},
          {"id": "lost", "branch": "lost", "state": "pushed", "created": now - 2 * h, "pushed_at": now - (q.NO_RUN_H + 1) * h},
          {"id": "live", "branch": "live", "state": "pushed", "created": now - 2 * h, "pushed_at": now - (q.NO_RUN_H + 1) * h,
           "run_id": 7}]
    got = q.expire(ts, now)
    check("a waiting ticket past MAX_WAIT_H and a pushed one with no run past NO_RUN_H finish",
          sorted(got) == ["lost", "old"] and ts[0]["conclusion"] == "expired" and ts[2]["conclusion"] == "no_run", str(ts))
    check("a fresh waiter and a pushed ticket with a run stay", ts[1]["state"] == "waiting" and ts[3]["state"] == "pushed")

    pushed = []
    def fake(t):
        if t["id"] == "theirs":
            raise q.NotMine(t["id"])
        pushed.append(t["id"])
        t["state"] = "pushed"
        return True
    q2 = [{"id": "theirs", "mode": "exclusive", "state": "waiting", "os": "linux", "created": 1},
          {"id": "mine", "mode": "exclusive", "state": "waiting", "os": "linux", "created": 2}]
    q.dispatch(q2, push_fn = fake)
    check("an unreachable exclusive head holds its lane for its owner's tick (scan 1211 #1), not failed",
          pushed == [] and q2[0]["state"] == "waiting" and "push_failures" not in q2[0]
          and q2[0].get("unreachable_since"), str(q2))
    q2[0]["unreachable_since"] -= q.NOTMINE_HOLD_S + 1
    q.dispatch(q2, push_fn = fake)
    check("past NOTMINE_HOLD_S it is skipped and the next one goes",
          pushed == ["mine"] and q2[0]["state"] == "waiting" and "push_failures" not in q2[0], str(q2))
    with tempfile.TemporaryDirectory() as td:
        locked = Path(td) / "home"
        (locked / "ws").mkdir(parents = True)
        os.chmod(locked, 0o000)
        try:
            t = {"id": "x", "dir": str(locked / "ws" / "ci"), "user": "someone-else", "branch": "b"}
            raised = False
            try:
                q.push(t)
            except q.NotMine:
                raised = True
            check("push() on another user's unreachable dir raises NotMine instead of ending the ticket",
                  raised and "push_failures" not in t, str(t))
        finally:
            os.chmod(locked, 0o755)
    # A dir another user may read, but git refuses their repo there (12-22: two good tickets at 1/3 failures), or
    # this user may not write in it: `git init` there ended 8 good tickets push_failed after three ticks (12-22).
    real = q.subprocess.run
    for has_git, said in ((True, "fatal: detected dubious ownership in repository at '/x'"),
                          (False, "/x/.git: Permission denied"),
                          (True, "error: insufficient permission for adding an object to repository database\n"
                                 "error: open(\"a\"): Permission denied")):
        def refuse(cmd, *_a, said = said, **_k):
            raise subprocess.CalledProcessError(128, cmd, stderr = said)
        with tempfile.TemporaryDirectory() as td:
            if has_git:
                (Path(td) / ".git").mkdir()
            q.subprocess.run = refuse
            try:
                for user, want in (("someone-else", True), (q.getpass.getuser(), False)):
                    t, raised = {"id": "x", "dir": td, "user": user, "branch": "b"}, False
                    try:
                        q.push(t)
                    except q.NotMine:
                        raised = True
                    check(f"git refusing the repo of {'another user' if want else 'this user'} "
                          f"{'is not' if want else 'is'} counted as a failed push ({said.split(':')[-1].strip()[:40]})",
                          raised == want and (t.get("push_failures", 0) == 0) == want, str(t))
            finally:
                q.subprocess.run = real
    # The real thing: git in a dir this user cannot write.
    if os.geteuid() != 0:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td) / "ticket"
            d.mkdir()
            os.chmod(d, 0o555)
            t, raised = {"id": "x", "dir": str(d), "user": "someone-else", "branch": "b"}, False
            try:
                q.push(t)
            except q.NotMine:
                raised = True
            finally:
                os.chmod(d, 0o755)
            check("git init in another user's read-only dir leaves the ticket to its owner",
                  raised and "push_failures" not in t and t.get("state") != "done", str(t))


def test_push_queue_locks_through_a_read_only_lock_file() -> None:
    print("\npush_queue: another user's 0644 queue.lock still gives an exclusive lock")
    import fcntl
    import tempfile
    if os.geteuid() == 0:
        check("read-only lock (skipped as root: the mode bit is ignored)", False, "run as a normal user")
        return
    q = _load(ROOT / "push_queue.py")
    with tempfile.TemporaryDirectory() as td:
        old = os.environ.get("AMD_CI_QUEUE_DIR")
        os.environ["AMD_CI_QUEUE_DIR"] = td
        try:
            lock = Path(td) / "queue.lock"
            lock.write_text("", encoding = "utf-8")
            os.chmod(lock, 0o444)
            with q.locked_state() as state:
                state["tickets"].append({"id": "x"})
                probe = os.open(lock, os.O_RDONLY)
                try:
                    fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    held = False
                except OSError:
                    held = True
                finally:
                    os.close(probe)
            saved = json.loads((Path(td) / "queue.json").read_text(encoding = "utf-8"))
            check("lock is held exclusively and the state is written back",
                  held and saved["tickets"] == [{"id": "x"}], f"held={held} {saved}")
            tick = Path(td) / "tick.lock"
            tick.write_text("", encoding = "utf-8")
            os.chmod(tick, 0o444)
            with q.tick_lock() as mine:
                check("another user's 0644 tick.lock still lets a tick run", mine is True, str(mine))
        finally:
            if old is None:
                os.environ.pop("AMD_CI_QUEUE_DIR", None)
            else:
                os.environ["AMD_CI_QUEUE_DIR"] = old



def test_scaffold_windows_rocm_torch_and_timeout() -> None:
    print("\n--windows-rocm-torch installs and gates ROCm torch, stops orphans; --timeout-minutes reaches the measuring job")
    with tempfile.TemporaryDirectory() as td:
        spec = "torch[device-gfx1151]==2.11.0+rocm7.14.0 torchvision[device-gfx1151]==0.26.0+rocm7.14.0"
        out = Path(td) / "w"
        r = subprocess.run([sys.executable, str(ROOT / "scaffold.py"), "--pr", "1", "--out", str(out), "--branch", "b",
                            "--windows", "--tests", "tests/test_x.py", "--windows-rocm-torch", spec,
                            "--timeout-minutes", "240"], capture_output = True, text = True)
        check("scaffolding succeeds", r.returncode == 0, r.stdout + r.stderr)
        wf = out / ".github" / "workflows" / "b.yml"
        text = wf.read_text(encoding = "utf-8") if wf.is_file() else ""
        check("ROCm torch comes from AMD's multi-arch index",
              "repo.amd.com/rocm/whl-multi-arch/" in text and f'--spec "{spec}"' in text,
              text[:300])
        check("and the job then gates on a working gfx1151 HIP device",
              "--require rocm gpu --expect-arch gfx1151" in text)
        check("orphans under the runner temp dir are stopped before the venv is built and torch installed",
              "windows_preclean.ps1" in text
              and text.index("windows_preclean.ps1") < text.index("host_cache.py\" torch-venv") < text.index("whl-multi-arch"))
        check("the job venv is the host cache's torch venv; pytest installs under its pin, no plain venv first",
              "-m venv" not in text and 'pip install -q -c "$env:AMD_CI_WORK\\torch_pins.txt" pytest' in text, text[:200])
        pre = (ROOT / "lib" / "windows_preclean.ps1").read_text(encoding = "utf-8")
        check("an empty work root never matches every process",
              "$full.Length -gt 3" in pre and "Stop-Process" in pre and "RUNNER_TEMP" in pre)
        plain = Path(td) / "p"
        r = subprocess.run([sys.executable, str(ROOT / "scaffold.py"), "--pr", "1", "--out", str(plain), "--branch", "p",
                            "--windows", "--tests", "tests/test_x.py"], capture_output = True, text = True)
        pt = (plain / ".github" / "workflows" / "p.yml").read_text(encoding = "utf-8") if r.returncode == 0 else ""
        check("every Windows scaffold stops orphans, without --windows-rocm-torch too",
              "windows_preclean.ps1" in pt and "whl-multi-arch" not in pt, (r.stdout + r.stderr)[-300:])
        windows_job = text.split("  windows:", 1)[1] if "  windows:" in text else ""
        check("the Windows job gets the requested timeout", "timeout-minutes: 240" in windows_job.split("steps:")[0])
        check("the linux-control job keeps its own", "timeout-minutes: 10" in text)

        lin = Path(td) / "l"
        r = subprocess.run([sys.executable, str(ROOT / "scaffold.py"), "--pr", "1", "--out", str(lin), "--branch", "c",
                            "--tests", "tests/test_x.py", "--timeout-minutes", "180"], capture_output = True, text = True)
        lt = (lin / ".github" / "workflows" / "c.yml").read_text(encoding = "utf-8") if r.returncode == 0 else ""
        check("on Linux the gpu job gets it", r.returncode == 0 and "timeout-minutes: 180" in lt.split("  gpu:", 1)[-1],
              (r.stdout + r.stderr)[-300:])

        for label, extra in (("without --windows", ["--windows-rocm-torch", spec]),
                             ("with shell metacharacters", ["--windows", "--windows-rocm-torch", "torch; rm -rf x"])):
            bad = subprocess.run([sys.executable, str(ROOT / "scaffold.py"), "--pr", "1", "--out", str(Path(td) / "x"),
                                  *extra], capture_output = True, text = True)
            check(f"--windows-rocm-torch {label} is refused", bad.returncode != 0, bad.stdout + bad.stderr)


def test_push_queue_repushes_an_unchanged_dir_as_a_new_commit() -> None:
    print("\npush_queue: a re-submitted dir whose HEAD is already on the remote still starts a run")
    q = _load(ROOT / "push_queue.py")
    ident = {"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t"}
    saved = {k: os.environ.get(k) for k in ident}
    os.environ.update(ident)
    try:
        with tempfile.TemporaryDirectory() as td:
            remote = Path(td) / "remote.git"
            subprocess.run(["git", "init", "-q", "--bare", str(remote)], check = True)
            d = Path(td) / "ci"
            (d / ".github" / "workflows").mkdir(parents = True)
            (d / ".github" / "workflows" / "b.yml").write_text("on: push\n", encoding = "utf-8")
            (d / "f.txt").write_text("x\n", encoding = "utf-8")

            def tip():
                return subprocess.run(["git", "--git-dir", str(remote), "rev-parse", "refs/heads/b"],
                                      capture_output = True, text = True).stdout.strip()
            t1 = {"id": "a", "dir": str(d), "branch": "b", "remote": str(remote), "mode": "shared", "os": "linux"}
            check("the first push of a fresh dir succeeds", q.push(t1) is True, str(t1))
            first = tip()
            # A new ticket for the same, unchanged dir (re-scaffolded, re-submitted): its pushes count starts at 0.
            t2 = {"id": "b", "dir": str(d), "branch": "b", "remote": str(remote), "mode": "shared", "os": "linux"}
            check("the re-submission pushes", q.push(t2) is True, str(t2))
            second = tip()
            check("as a NEW commit, so the push event starts a run instead of holding the slot for NO_RUN_H",
                  bool(first) and bool(second) and first != second, f"{first} -> {second}")
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


# ---- 2026-11-18 tooling fixes. Each body runs under _guarded so a missing attribute on an older
# toolkit is a FAIL line, not a crash that hides every later check.

def _guarded(fn) -> None:
    try:
        fn()
    except BaseException as e:  # noqa: BLE001
        check(f"{fn.__name__} ran to completion", False, f"{type(e).__name__}: {str(e)[-300:]}")


class _GitIdentity:
    KEYS = {"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t"}

    def __enter__(self):
        self.saved = {k: os.environ.get(k) for k in self.KEYS}
        os.environ.update(self.KEYS)

    def __exit__(self, *exc):
        for k, v in self.saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _ci_dir(d: Path, probe: bool = True) -> None:
    """A minimal branch dir: a workflow naming one probe, and (optionally) that probe."""
    (d / ".github" / "workflows").mkdir(parents = True, exist_ok = True)
    (d / ".github" / "workflows" / "b.yml").write_text(
        "on: push\njobs:\n  gpu:\n    steps:\n      - run: python3 amd_ci/probes/p.py\n", encoding = "utf-8")
    if probe:
        (d / "amd_ci" / "probes").mkdir(parents = True, exist_ok = True)
        (d / "amd_ci" / "probes" / "p.py").write_text("print(1)\n", encoding = "utf-8")


def _remote_files(remote: Path, ref: str = "refs/heads/b") -> dict[str, str]:
    names = subprocess.run(["git", "--git-dir", str(remote), "ls-tree", "-r", "--name-only", ref],
                           capture_output = True, text = True).stdout.split()
    return {n: subprocess.run(["git", "--git-dir", str(remote), "show", f"{ref}:{n}"],
                              capture_output = True, text = True).stdout for n in names}


def test_push_queue_never_pushes_nothing_to_test() -> None:
    print("\npush_queue: an interrupted init, uncommitted edits and an empty dir never become an empty push")
    q = _load(ROOT / "push_queue.py")
    with _GitIdentity(), tempfile.TemporaryDirectory() as td:
        td = Path(td)

        def ticket(d, remote):
            return {"id": d.name, "dir": str(d), "branch": "b", "remote": str(remote), "mode": "shared",
                    "os": "linux", "state": "waiting"}

        # 1. A submit killed right after `git init` (2026-11-18: five branches pushed as empty commits).
        remote = td / "r1.git"
        subprocess.run(["git", "init", "-q", "--bare", str(remote)], check = True)
        d = td / "interrupted"
        _ci_dir(d)
        subprocess.run(["git", "init", "-q", str(d)], check = True)
        t = ticket(d, remote)
        q.push(t)
        files = _remote_files(remote)
        check("an interrupted init pushes the dir's files, not an empty tree",
              ".github/workflows/b.yml" in files and "amd_ci/probes/p.py" in files, f"{sorted(files)} {t}")

        # 2. Edits made after an earlier push (amd_17780: the fix never left the machine).
        (d / "amd_ci" / "probes" / "p.py").write_text("print(2)\n", encoding = "utf-8")
        q.push(ticket(d, remote))
        check("a re-submitted dir pushes its uncommitted edits",
              _remote_files(remote).get("amd_ci/probes/p.py") == "print(2)\n", str(_remote_files(remote)))

        # 3. Nothing to test: refused loudly, finished, never pushed.
        remote2 = td / "r2.git"
        subprocess.run(["git", "init", "-q", "--bare", str(remote2)], check = True)
        empty = td / "empty"
        empty.mkdir()
        (empty / "notes.txt").write_text("x\n", encoding = "utf-8")
        t = ticket(empty, remote2)
        ok = q.push(t)
        check("a dir with no workflow is refused, not pushed",
              ok is False and not _remote_files(remote2), f"{ok} {sorted(_remote_files(remote2))}")
        check("and the ticket ends as push_refused at once, with the reason",
              t.get("state") == "done" and t.get("conclusion") == "push_refused"
              and "workflows" in str(t.get("last_error")), str(t))

        # 4. A workflow naming a probe the dir does not carry.
        noprobe = td / "noprobe"
        _ci_dir(noprobe, probe = False)
        t = ticket(noprobe, remote2)
        ok = q.push(t)
        check("a workflow whose probe is missing is refused, naming the file",
              ok is False and not _remote_files(remote2) and "amd_ci/probes/p.py" in str(t.get("last_error")), str(t))
        check("submit-time check names it too",
              "amd_ci/probes/p.py" in str(q.check_dir(noprobe)) and q.check_dir(d) is None,
              f"{q.check_dir(noprobe)} / {q.check_dir(d)}")
        win = ['            --probe "$env:GITHUB_WORKSPACE/amd_ci/probes/w.py" `',
               '& $env:AMD_CI_PY "$env:GITHUB_WORKSPACE\\amd_ci\\lib\\gate.py" --no-torch',
               '  PATCH_FILE: "amd_ci/patches/fix.diff"', '  PATCH_FILE: ""']
        check("workflow refs read PowerShell paths and the patch file",
              q.workflow_refs(["\n".join(win)]) == {"amd_ci/probes/w.py", "amd_ci/lib/gate.py", "amd_ci/patches/fix.diff"},
              str(q.workflow_refs(["\n".join(win)])))
        noted = ["      # was amd_ci/probes/old_name.py before the rename", "    #  see amd_ci/lib/legacy.py",
                 '      run: python amd_ci/probes/w.py  # trailing note keeps the real ref']
        check("a YAML comment naming a file is not a file the workflow runs",
              q.workflow_refs(["\n".join(noted)]) == {"amd_ci/probes/w.py"}, str(q.workflow_refs(["\n".join(noted)])))


def test_scaffold_patch_on_windows() -> None:
    print("\n--patch --windows: the Windows leg takes head patches, byte-exact through a CRLF checkout")
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        fix = td / "fix.diff"
        fix.write_text("--- a/f\n+++ b/f\n@@ -1 +1 @@\n-a\n+b\n", encoding = "utf-8")
        out = td / "ciw"
        r = subprocess.run([sys.executable, str(ROOT / "scaffold.py"), "--pr", "1", "--windows", "--branch", "bw",
                            "--out", str(out), "--patch", str(fix), "--patch-base", "a" * 40],
                           capture_output = True, text = True)
        check("scaffold accepts --patch with --windows", r.returncode == 0, (r.stdout + r.stderr)[-400:])
        wf = out / ".github" / "workflows" / "bw.yml"
        text = wf.read_text(encoding = "utf-8") if wf.is_file() else ""
        import hashlib
        want = hashlib.sha256(fix.read_bytes()).hexdigest()
        check("the Windows workflow renders PATCH_BASE / PATCH_FILE / PATCH_SHA256",
              f'PATCH_BASE: "{"a" * 40}"' in text and 'PATCH_FILE: "amd_ci/patches/fix.diff"' in text
              and f'PATCH_SHA256: "{want}"' in text, text[:1500])
        check("and Resolve states hands them to states.py",
              '"--patch-base", $env:PATCH_BASE' in text and "Join-Path $env:GITHUB_WORKSPACE $env:PATCH_FILE" in text
              and '"--patch-sha256", $env:PATCH_SHA256' in text, "")
        check("the diff ships on the branch", (out / "amd_ci" / "patches" / "fix.diff").is_file())
        lint = subprocess.run([sys.executable, str(ROOT / "lib" / "lint_workflow.py"), str(wf)],
                              capture_output = True, text = True) if wf.is_file() else None
        check("the patched Windows workflow lints clean", lint is not None and lint.returncode == 0,
              (lint.stdout + lint.stderr)[-400:] if lint else "no workflow")
        r = subprocess.run([sys.executable, str(ROOT / "scaffold.py"), "--pr", "1", "--branch", "bl",
                            "--out", str(td / "cil"), "--patch", str(fix), "--patch-base", "a" * 40, "--no-suites"],
                           capture_output = True, text = True)
        lt = (td / "cil" / ".github" / "workflows" / "bl.yml")
        lt = lt.read_text(encoding = "utf-8") if lt.is_file() else ""
        check("the Linux workflow passes the recorded sha256 too",
              f'PATCH_SHA256: "{want}"' in lt and "--patch-sha256 $PATCH_SHA256" in lt, (r.stdout + r.stderr)[-300:])


def _crlf_git_env(td: Path) -> dict:
    """Git as on the Windows runner: core.autocrlf=true from a global config (repo config still wins)."""
    cfg = td / "gitconfig_crlf"
    cfg.write_text("[core]\n\tautocrlf = true\n[user]\n\tname = t\n\temail = t@t\n", encoding = "utf-8")
    return {**os.environ, "GIT_CONFIG_GLOBAL": str(cfg), "GIT_CONFIG_NOSYSTEM": "1"}


def test_crlf_checkouts_compare_byte_for_byte() -> None:
    print("\nCRLF: a Windows-style checkout keeps the branch, the patch and the PR's files byte-exact")
    with _GitIdentity(), tempfile.TemporaryDirectory() as td:
        td = Path(td)
        env = _crlf_git_env(td)
        def g(d, *a):
            return subprocess.run(["git", *a], cwd = d, env = env, capture_output = True, text = True,
                                  check = True).stdout.strip()
        # The upstream repo, LF as committed.
        up = td / "up"
        up.mkdir()
        g(up, "init", "-q", "-b", "main")
        (up / "f").write_bytes(b"a\nkeep\n")
        g(up, "add", "f")
        g(up, "commit", "-q", "-m", "c")
        sha = g(up, "rev-parse", "HEAD")
        fix = td / "fix.diff"
        fix.write_bytes(b"--- a/f\n+++ b/f\n@@ -1,2 +1,2 @@\n-a\n+b\n keep\n")
        # The CI branch, scaffolded, committed, then checked out the way the Windows runner does. The
        # branch's line-ending handling is the same whichever template it carries.
        out = td / "ci"
        r = subprocess.run([sys.executable, str(ROOT / "scaffold.py"), "--pr", "1", "--branch", "bw",
                            "--out", str(out), "--patch", str(fix), "--patch-base", sha],
                           capture_output = True, text = True)
        check("scaffold (--patch) succeeds", r.returncode == 0, (r.stdout + r.stderr)[-300:])
        if r.returncode != 0:
            return
        g(out, "init", "-q")
        g(out, "add", "-A")
        g(out, "commit", "-q", "-m", "ci")
        co = td / "runner_checkout"
        subprocess.run(["git", "clone", "-q", str(out), str(co)], env = env, check = True, capture_output = True)
        shipped = co / "amd_ci" / "patches" / "fix.diff"
        check("the patch survives a core.autocrlf=true checkout byte for byte",
              shipped.is_file() and shipped.read_bytes() == fix.read_bytes(),
              repr(shipped.read_bytes()[:40]) if shipped.is_file() else "missing")
        probe = co / "amd_ci" / "lib" / "states.py"
        check("so do the toolkit's own files", b"\r\n" not in probe.read_bytes())
        # states.py on that checkout, under the same git config.
        st0 = [sys.executable, str(co / "amd_ci" / "lib" / "states.py"), "--repo", str(up), "--pr", "0",
               "--patch-base", sha]
        r = subprocess.run(st0 + ["--patch", str(shipped), "--root", str(td / "w0"), "--out", str(td / "s0.json")],
                           env = env, capture_output = True, text = True)
        base_f, head_f = td / "w0" / "states" / "base" / "f", td / "w0" / "states" / "head" / "f"
        check("states.py applies the shipped patch on a CRLF-configured git", r.returncode == 0 and head_f.is_file()
              and head_f.read_bytes() == b"b\nkeep\n", (r.stdout + r.stderr)[-300:])
        check("and the PR's files are checked out LF, byte-equal to the Linux leg",
              base_f.is_file() and base_f.read_bytes() == b"a\nkeep\n",
              repr(base_f.read_bytes()) if base_f.is_file() else "missing")
        import hashlib
        want = hashlib.sha256(fix.read_bytes()).hexdigest()
        st = st0 + ["--patch-sha256", want]
        # A patch an older branch (no .gitattributes) shipped with CRLF: restored, and a different one refused.
        crlf = td / "crlf.diff"
        crlf.write_bytes(fix.read_bytes().replace(b"\n", b"\r\n"))
        r = subprocess.run(st + ["--patch", str(crlf), "--root", str(td / "w2"), "--out", str(td / "s2.json")],
                           env = env, capture_output = True, text = True)
        check("a patch whose only change is CRLF is restored to LF and applies",
              r.returncode == 0 and (td / "w2" / "states" / "head" / "f").read_bytes() == b"b\nkeep\n",
              (r.stdout + r.stderr)[-300:])
        other = td / "other.diff"
        other.write_bytes(fix.read_bytes().replace(b"+b", b"+c"))
        r = subprocess.run(st + ["--patch", str(other), "--root", str(td / "w3"), "--out", str(td / "s3.json")],
                           env = env, capture_output = True, text = True)
        check("a patch that changed in transit is refused, no states.json",
              r.returncode != 0 and "sha256" in r.stderr and not (td / "s3.json").exists(), r.stderr[-300:])
    eol = _load(ROOT / "lib" / "eol.py")
    with tempfile.TemporaryDirectory() as td:
        a, b = Path(td) / "a", Path(td) / "b"
        a.write_bytes(b"x\ny\n")
        b.write_bytes(b"x\r\ny\r\n")
        check("eol.sha256_lf / same_text treat a CRLF and an LF copy as the same text",
              eol.sha256_lf(a) == eol.sha256_lf(b) and eol.same_text(a, b) and eol.read_text_lf(b) == "x\ny\n")


def test_extra_states_are_judged_on_what_they_ran() -> None:
    print("\nThe merge state is judged on what it ran, not on the head's timing / training")
    diff = _load(ROOT / "lib" / "differential.py")

    def head_rules(o):
        bad = [] if o.get("kernels") else ["no kernel measurements"]
        bad += [f"test {t} fails" for t in o.get("failed", [])]
        return (not bad, "; ".join(bad))

    class Crit:
        MODE = "differential"
        base_shows_defect = staticmethod(lambda o: True)
        head_is_fixed = staticmethod(head_rules)

    class WithHook(Crit):
        @staticmethod
        def state_is_fixed(name, o):
            return (not o.get("failed"), "; ".join(o.get("failed", [])))

    base, head = {"kernels": None}, {"kernels": {"k": 1}}
    merge_tests_only = {"failed": []}
    v, why = diff._decide(WithHook, {"base": base, "head": head, "merge": merge_tests_only}, [])
    check("state_is_fixed judges a tests-only merge state: CONFIRMED", v == "CONFIRMED", f"{v}: {why}")
    v, why = diff._decide(WithHook, {"base": base, "head": head, "merge": {"failed": ["t_x"]}}, [])
    check("a real failure at the merge state is FIX_INCOMPLETE, naming the state and why",
          v == "FIX_INCOMPLETE" and "`merge`" in why and "t_x" in why, f"{v}: {why}")
    v, why = diff._decide(Crit, {"base": base, "head": head,
                                 "merge": {"failed": [], "_skipped": ["kernel timing", "training"]}}, [])
    check("a merge observation listing `_skipped` is not judged by head rules: INCONCLUSIVE, said so",
          v == "INCONCLUSIVE" and "not judged" in why and "kernel timing" in why and "state_is_fixed" in why,
          f"{v}: {why}")
    v, why = diff._decide(Crit, {"base": base, "head": head,
                                 "merge": {"failed": ["t_x", "t_y", "t_z"], "_skipped": ["timing"]}}, [])
    check("`_skipped` never turns a broken merge state into CONFIRMED", v != "CONFIRMED", f"{v}: {why}")
    v, why = diff._decide(Crit, {"base": base, "head": head, "merge": merge_tests_only}, [])
    check("without either, head rules still apply, and the reason names the state",
          v == "FIX_INCOMPLETE" and "`merge`" in why and "no kernel measurements" in why, f"{v}: {why}")
    v, why = diff._decide(WithHook, {"base": base, "head": {"kernels": None}, "merge": merge_tests_only}, [])
    check("a head that is not fixed stays FIX_INCOMPLETE whatever the merge state says",
          v == "FIX_INCOMPLETE" and "head did not clear" in why, f"{v}: {why}")


def test_scaffold_keeps_files_it_did_not_ship() -> None:
    print("\nscaffold never deletes probes / criteria someone added; --overlay brings them in")
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        out = td / "ci"
        mine = out / "amd_ci" / "probes" / "mine_probe.py"
        mine.parent.mkdir(parents = True)
        mine.write_text("# mine\n", encoding = "utf-8")
        stale = out / "amd_ci" / "lib" / "differential.py"
        stale.parent.mkdir(parents = True)
        stale.write_text("# stale copy\n", encoding = "utf-8")
        r = subprocess.run([sys.executable, str(ROOT / "scaffold.py"), "--pr", "1", "--out", str(out),
                            "--probe", "amd_ci/probes/mine_probe.py"], capture_output = True, text = True)
        check("scaffold into a dir holding a user probe succeeds", r.returncode == 0, (r.stdout + r.stderr)[-300:])
        check("the user probe is still there", mine.is_file() and mine.read_text(encoding = "utf-8") == "# mine\n")
        check("a toolkit file is refreshed from the toolkit",
              stale.read_text(encoding = "utf-8") == (ROOT / "lib" / "differential.py").read_text(encoding = "utf-8"))
        check("and the kept file is reported", "mine_probe.py" in r.stdout, r.stdout[-300:])
        ov = td / "overlay"
        (ov / "criteria").mkdir(parents = True)
        (ov / "criteria" / "mine_crit.py").write_text("MODE = 'regression'\n", encoding = "utf-8")
        r = subprocess.run([sys.executable, str(ROOT / "scaffold.py"), "--pr", "1", "--out", str(td / "ci2"),
                            "--overlay", str(ov), "--criteria", "amd_ci/criteria/mine_crit.py"],
                           capture_output = True, text = True)
        check("--overlay copies its criteria into the branch",
              r.returncode == 0 and (td / "ci2" / "amd_ci" / "criteria" / "mine_crit.py").is_file(),
              (r.stdout + r.stderr)[-300:])


def _scaffold(args: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(ROOT / "scaffold.py"), *args], capture_output = True, text = True)


def test_multi_target_scaffold_has_no_matrix_traps() -> None:
    print("\nscaffold --pr A,B / --batch: literal jobs, one exclusive gpu_batch job, one verdict per target")
    import yaml
    lint = _load(ROOT / "lib" / "lint_workflow.py")
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        r = _scaffold(["--pr", "11,12", "--probe", "bf16", "--out", str(td / "x"), "--branch", "bx"])
        check("--pr 11,12 scaffolds and lints clean", r.returncode == 0, (r.stdout + r.stderr)[-400:])
        wf = td / "x" / ".github" / "workflows" / "bx.yml"
        doc = yaml.safe_load(wf.read_text(encoding = "utf-8")) if wf.is_file() else {"jobs": {}}
        jobs = doc.get("jobs") or {}
        check("jobs: suites per target + ONE gpu_batch", sorted(jobs) == ["gpu_batch", "suites_t1", "suites_t2"], str(sorted(jobs)))
        check("no strategy.matrix anywhere", not any("strategy" in (j or {}) for j in jobs.values()))
        gb = jobs.get("gpu_batch") or {}
        check("gpu_batch holds the exclusive group once", (gb.get("concurrency") or {}).get("group") == "amd-ci-gfx1151-gpu")
        names = [st.get("name") or "" for st in gb.get("steps") or []]
        check("each target resolves and measures in its own steps",
              ["Resolve states (t1, PR 11)", "Resolve states (t2, PR 12)"] == [n for n in names if n.startswith("Resolve")]
              and ["Differential (t1, PR 11)", "Differential (t2, PR 12)"] == [n for n in names if n.startswith("Differential")],
              str(names))
        runs = "\n".join(str(st.get("run") or "") for st in gb.get("steps") or [])
        check("targets write to their own out dirs", "out/t1/gpu" in runs and "out/t2/gpu" in runs and "out/t1/states.json" in runs)
        check("a failed target does not stop the next", all(str(st.get("if", "")).startswith("${{ !cancelled() &&")
                                                           for st in gb["steps"]
                                                           if str(st.get("name", "")).startswith("Differential")))
        check("the batch summary judges every target", "batch_summary.py" in runs and "t1=11 t2=12" in runs)
        envs = [(st.get("env") or {}).get("PR") for st in gb.get("steps") or [] if str(st.get("name", "")).startswith("Resolve")]
        check("per-target PR env rides on its Resolve step", envs == ["11", "12"], str(envs))
        check("no workflow-level PR env left", "PR" not in (doc.get("env") or {}))
        check("suites jobs carry their own PR", [(jobs[k].get("env") or {}).get("PR") for k in ("suites_t1", "suites_t2")] == ["11", "12"])
        arts = re.findall(r"(?m)^          name: (\S+)$", wf.read_text(encoding = "utf-8")) if wf.is_file() else []
        check("artifact names are unique", len(arts) == len(set(arts)) and len(arts) == 5, str(arts))  # 2 suites, 2 per-target uploads, the batch
        man = json.loads((td / "x" / "amd_ci_batch.json").read_text(encoding = "utf-8")) if (td / "x" / "amd_ci_batch.json").is_file() else {}
        check("manifest records both targets and the mode", man.get("mode") == "exclusive" and len(man.get("targets", [])) == 2)
        check("the workflow lints clean", not [f for f in lint.lint_workflow(wf) if f[0].startswith("E")] if wf.is_file() else False)

        r = _scaffold(["--pr", "11,12", "--shared-gpu", "--no-suites", "--out", str(td / "s"), "--branch", "bs"])
        jobs = (yaml.safe_load((td / "s" / ".github" / "workflows" / "bs.yml").read_text(encoding = "utf-8")) or {}).get("jobs") \
            if r.returncode == 0 else {}
        check("--shared-gpu: one ungrouped gpu job per target", sorted(jobs or {}) == ["gpu_t1", "gpu_t2"]
              and not any((j or {}).get("concurrency") for j in (jobs or {}).values()), (r.stdout + r.stderr)[-300:])

        r = _scaffold(["--pr", "11,12", "--shared-gpu", "--one-job", "--no-suites", "--out", str(td / "s1"), "--branch", "bs1"])
        jobs = (yaml.safe_load((td / "s1" / ".github" / "workflows" / "bs1.yml").read_text(encoding = "utf-8")) or {}).get("jobs") \
            if r.returncode == 0 else {}
        gb = (jobs or {}).get("gpu_batch") or {}
        check("--shared-gpu --one-job: one ungrouped gpu_batch job", sorted(jobs or {}) == ["gpu_batch"]
              and not gb.get("concurrency") and (gb.get("env") or {}).get("AMD_CI_SHARED_GPU") == "1"
              and "shared GPU" in gb.get("name", ""), (r.stdout + r.stderr)[-300:])
        r = _scaffold(["--pr", "11,12", "--windows", "--windows-studio", "--probe", "bf16", "--out", str(td / "w"), "--branch", "bw"])
        wtext = (td / "w" / ".github" / "workflows" / "bw.yml").read_text(encoding = "utf-8") if r.returncode == 0 else ""
        jobs = (yaml.safe_load(wtext) or {}).get("jobs") if wtext else {}
        check("--windows: one windows job per target and one linux-control",
              sorted(jobs or {}) == ["linux-control", "windows_t1", "windows_t2"], (r.stdout + r.stderr)[-300:])
        check("--windows-studio runs the setup check with unsloth required and pins torch",
              "amd_setup_check.py" in wtext and "--unsloth required" in wtext and "constraints.py" in wtext
              and "AMD_CI_NO_TORCH" not in wtext)

        batch = td / "targets.json"
        batch.write_text(json.dumps({"targets": [{"pr": 21, "tests": ["tests/a.py"], "label": "alpha"},
                                                 {"pr": 22, "probe": "bf16", "label": "beta"}]}), encoding = "utf-8")
        r = _scaffold(["--batch", str(batch), "--out", str(td / "b"), "--branch", "bb", "--no-suites"])
        btext = (td / "b" / ".github" / "workflows" / "bb.yml").read_text(encoding = "utf-8") if r.returncode == 0 else ""
        check("--batch FILE: each target keeps its own probe / tests and label",
              "--tests tests/a.py" in btext and "bf16_probe.py" in btext and "Differential (beta, PR 22)" in btext,
              (r.stdout + r.stderr)[-300:])
        batch.write_text(json.dumps([{"pr": 1, "label": "same"}, {"pr": 2, "label": "same"}]), encoding = "utf-8")
        r = _scaffold(["--batch", str(batch), "--out", str(td / "dup")])
        check("duplicate labels are refused", r.returncode != 0 and "unique" in (r.stdout + r.stderr))
        r = _scaffold(["--pr", "1", "--out", str(td / "one"), "--branch", "b1"])
        one = (td / "one" / ".github" / "workflows" / "b1.yml").read_text(encoding = "utf-8") if r.returncode == 0 else ""
        check("a single --pr still emits the plain suites + gpu jobs",
              "\n  suites:\n" in one and "\n  gpu:\n" in one and 'PR: "1"' in one)


def test_setup_lint_rules() -> None:
    print("\nlint: torch before the first probe (E109), constraints after it (E110), matrix traps (E111, E106, E108), W105")
    lint = _load(ROOT / "lib" / "lint_workflow.py")

    def codes(yml: str) -> list[str]:
        with tempfile.NamedTemporaryFile("w", suffix = ".yml", delete = False, encoding = "utf-8") as fh:
            fh.write(yml)
        try:
            return [f[0] for f in lint.lint_workflow(Path(fh.name))]
        finally:
            Path(fh.name).unlink()

    head = "on: push\njobs:\n  g:\n    runs-on: [self-hosted, Linux, strix-halo, devlab-dispatch]\n"
    no_torch = head + "    steps:\n      - run: |\n          python3 -m venv v\n          v/bin/python -m pip install pytest\n" \
                      "          v/bin/python amd_ci/lib/differential.py --probe amd_ci/probes/x.py\n"
    check("E109: a probe in a fresh venv with no torch", "E109" in codes(no_torch))
    check("E109 silent when the job declares AMD_CI_NO_TORCH",
          "E109" not in codes(no_torch.replace("    steps:", "    env:\n      AMD_CI_NO_TORCH: \"1\"\n    steps:", 1)))
    torch_ok = head + "    steps:\n      - run: |\n          python3 -m venv v\n" \
                      "          v/bin/python -m pip install torch==2.11.0+rocm7.13.0 --index-url https://x\n" \
                      "          v/bin/python amd_ci/lib/constraints.py --out c.txt --github-env\n" \
                      "          export PIP_CONSTRAINT=c.txt\n" \
                      "          v/bin/python -m pip install lpips\n" \
                      "          v/bin/python amd_ci/lib/differential.py --probe amd_ci/probes/x.py\n"
    check("torch install + constraints + later install: clean", not {"E109", "E110"} & set(codes(torch_ok)), str(codes(torch_ok)))
    unpinned = torch_ok.replace("          v/bin/python amd_ci/lib/constraints.py --out c.txt --github-env\n", "") \
        .replace("          export PIP_CONSTRAINT=c.txt\n", "")
    check("E110: an install after torch with no constraints", "E110" in codes(unpinned))
    check("--no-deps is allowed", "E110" not in codes(unpinned.replace("install lpips", "install --no-deps lpips")))
    matrix = head + "    strategy:\n      matrix:\n        pr: [1, 2, 3]\n    concurrency:\n      group: amd-ci-gfx1151-gpu\n" \
                    "    steps:\n      - run: echo ${{ matrix.pr }}\n"
    check("E111: strategy.matrix in the GPU concurrency group", "E111" in codes(matrix))
    expr = "on: push\njobs:\n  g:\n    strategy:\n      matrix:\n        os: [Linux, Windows]\n" \
           "    runs-on: [self-hosted, '${{ matrix.os }}', strix-halo, devlab-dispatch]\n    steps:\n      - run: echo hi\n"
    check("E106: an expression in runs-on", "E106" in codes(expr))
    timing = head + "    env:\n      AMD_CI_SHARED_GPU: \"1\"\n    strategy:\n      matrix:\n        include:\n" \
                    "          - probe: amd_ci/probes/kernel_bench_probe.py\n    steps:\n      - run: echo ${{ matrix.probe }}\n"
    check("E108: a timing probe named in matrix.include", "E108" in codes(timing))
    w105 = head + "    steps:\n      - run: python3 amd_ci/lib/gate.py --no-torch --require rocm gpu\n"
    check("W105: a pre-install gate that can never pass", "W105" in codes(w105))
    for name in ("workflow.yml", "workflow_windows.yml"):
        got = [f for f in lint.lint_workflow(ROOT / "templates" / name) if f[0] in ("E109", "E110", "E111", "W105")]
        check(f"the shipped {name} passes the setup rules", not got, str(got))


def test_packs_count_measured_minutes() -> None:
    print("\npush_queue: a pack adds up the measured minutes of its members, not their estimates")
    q = _load(ROOT / "push_queue.py")
    now = time.time()
    P = [{"id": f"p{i}", "mode": "exclusive", "state": "waiting", "os": "linux", "created": now + i, "user": "u",
          "branch": f"amd-ci-r{i}-lvk", "pack_key": "k", "group": q.GPU_GROUP, "est_min": 100.0} for i in range(3)]
    check("by their estimates (100 min each) nothing packs", q.pack_mates(P[0], P) == [])
    holds = {"holds": {"u|r-lvk|linux": [{"min": m, "t": now - 9} for m in (40, 42, 90)]}}
    q.note_measured(holds, P)
    got = [w["id"] for w in q.pack_mates(P[0], P)]
    check("by the measured median of the family (42 min) all three do", got == ["p1", "p2"], str(got))
    holds["holds"]["u|r-lvk|linux"].pop()
    q.note_measured(holds, P)
    check("two holds are no median: back to the estimates", q.pack_mates(P[0], P) == [] and "hold_est" not in P[0])
    holds["holds"]["u|r-lvk|linux"] += [{"min": 140, "t": now}] * 3
    for t in P:
        t["est_min"] = 20.0
    q.note_measured(holds, P)
    with tempfile.TemporaryDirectory() as td:
        (Path(td) / "queue.json").write_text(json.dumps({"tickets": P, **holds}), encoding = "utf-8")
        old_dir, seen = os.environ.get("AMD_CI_QUEUE_DIR"), []
        os.environ["AMD_CI_QUEUE_DIR"] = td
        try:
            q.dispatch = lambda tickets, *_a, **_k: seen.extend(t.get("hold_est") for t in tickets)
            q.tick(probe = lambda: (True, ""))
        finally:
            os.environ.pop("AMD_CI_QUEUE_DIR")
            if old_dir is not None:
                os.environ["AMD_CI_QUEUE_DIR"] = old_dir
        check("a tick hands the medians to dispatch", seen == [140.0] * 3, str(seen))
    check("a measured hold over the estimate counts too", q.pack_mates(P[0], P) == [], str(P[0].get("hold_est")))


def test_host_cache_root_persists_and_never_holds_a_token() -> None:
    print("\nhost cache: a root an earlier job left wins, the per-job dirs never qualify, a credential turns it off")
    hc = _load(ROOT / "lib" / "host_cache.py")
    real_min = hc.MIN_FREE_GIB
    hc.MIN_FREE_GIB = 0
    try:
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            temp = td / "runner" / "_work" / "_temp"
            temp.mkdir(parents = True)
            env = {"AMD_CI_CACHE_NO_DEFAULTS": "1", "AMD_CI_CACHE_ROOT_PIN": str(td / "pin"), "RUNNER_TEMP": str(temp),
                   "GITHUB_RUN_ID": "7", "RUNNER_NAME": "ephemeral-x", "AMD_CI_CACHE_INSTALL": "1"}
            cands = hc.candidates(env)
            check("candidates: the pin, then the runner root beside _work", cands == [td / "pin", td / "runner" / "amd_ci_cache"],
                  str(cands))
            check("a candidate under RUNNER_TEMP / the workspace is never used (wiped every job)",
                  hc.candidates({**env, "AMD_CI_CACHE_ROOT_PIN": str(temp / "c"), "GITHUB_WORKSPACE": str(td / "ws")})
                  == [td / "runner" / "amd_ci_cache"])
            first, rep1 = hc.choose_root(env)
            check("first job: created, uv / pip dirs inside the root",
                  first["AMD_CI_CACHE_STATE"] == "created" and first["AMD_CI_CACHE_ROOT"] == str(td / "pin")
                  and first["UV_CACHE_DIR"] == str(td / "pin" / "uv") and first["PIP_CACHE_DIR"] == str(td / "pin" / "pip"),
                  str(first))
            plain = {k: v for k, v in env.items() if k != "AMD_CI_CACHE_INSTALL"}
            off_, rep0 = hc.choose_root({**plain, "GITHUB_RUN_ID": "6"})
            check("scan 1212: by default the root is kept for torch venvs but uv / pip caches stay the job's own",
                  off_.get("AMD_CI_CACHE_ROOT") == str(td / "pin") and "UV_CACHE_DIR" not in off_
                  and "PIP_CACHE_DIR" not in off_ and "UV_LINK_MODE" not in off_
                  and any("torch venvs only" in x and "chosen in" in x for x in rep0), f"{off_} {rep0}")
            check("every writable candidate is marked, so a persisting one is found later",
                  (td / "pin" / hc.MARKER).is_file() and (td / "runner" / "amd_ci_cache" / hc.MARKER).is_file())
            second, rep2 = hc.choose_root({**env, "GITHUB_RUN_ID": "8"})
            check("second job: REUSED, with the first job's run named", second["AMD_CI_CACHE_STATE"] == "reused"
                  and any("REUSED" in line and "run 7" in line for line in rep2), "\n".join(rep2))
            (td / "pin" / hc.MARKER).unlink()                    # the pin did not persist; the runner root did
            third, _ = hc.choose_root(env)
            check("a candidate an earlier job initialised beats an earlier-listed fresh one",
                  third["AMD_CI_CACHE_ROOT"] == str(td / "runner" / "amd_ci_cache") and third["AMD_CI_CACHE_STATE"] == "reused",
                  str(third))
            tok, rep = hc.choose_root({**env, "PIP_EXTRA_INDEX_URL": "https://user:s3cret@example.invalid/simple"})
            check("an index URL with a credential turns the cache off and is not echoed",
                  tok == {"AMD_CI_CACHE_ROOT": "", "AMD_CI_CACHE_STATE": "unavailable"}
                  and not any("s3cret" in line for line in rep), str(tok))
            hc.MIN_FREE_GIB = 10 ** 9
            low, rep = hc.choose_root(env)
            check("too little free space: unavailable, installs download as before", low["AMD_CI_CACHE_STATE"] == "unavailable"
                  and "UV_CACHE_DIR" not in low, "\n".join(rep))
            hc.MIN_FREE_GIB = 0
            la = td / "la"
            (la / "pip" / "Cache" / "http").mkdir(parents = True)
            win, _ = hc.choose_root({**env, "AMD_CI_CACHE_OS": "windows", "LOCALAPPDATA": str(la)})
            check("Windows keeps pip's warm profile cache; an empty uv default gets the root's",
                  win["PIP_CACHE_DIR"] == str(la / "pip" / "Cache") and win["UV_CACHE_DIR"].endswith("uv"), str(win))
            vd = td / "pin" / "venvs"
            for k in range(6):
                (vd / f"v{k}").mkdir(parents = True)
                (vd / f"v{k}" / "READY.json").write_text("{}", encoding = "utf-8")
                os.utime(vd / f"v{k}" / "READY.json", (1000 + k, 1000 + k))
            gone = hc.prune_venvs(td / "pin", keep = 4)
            check("prune keeps the 4 most recently used venvs", sorted(gone) == ["v0", "v1"]
                  and sorted(p.name for p in vd.iterdir()) == ["v2", "v3", "v4", "v5"], str(gone))
            # The bash preamble exports what host_cache.py chose, to this step and to $GITHUB_ENV.
            ghenv = td / "github_env"
            ghenv.write_text("", encoding = "utf-8")
            r = subprocess.run(["bash", "-c", f'source "{ROOT}/lib/preamble.sh" hc-test > /dev/null 2>&1; '
                                'echo "UV=$UV_CACHE_DIR"; echo "STATE=$AMD_CI_CACHE_STATE"'],
                               env = {**os.environ, **env, "GITHUB_ENV": str(ghenv), "AMD_CI_CACHE_MIN_FREE_GIB": "0",
                                      "HOME": str(td / "home")}, capture_output = True, text = True)
            check("preamble.sh exports UV_CACHE_DIR into the root and writes it to GITHUB_ENV (AMD_CI_CACHE_INSTALL=1)",
                  "UV=" + str(td) in r.stdout and "STATE=reused" in r.stdout
                  and "AMD_CI_CACHE_ROOT=" in ghenv.read_text(encoding = "utf-8"), r.stdout + r.stderr)
            r = subprocess.run(["bash", "-c", f'unset UV_CACHE_DIR; source "{ROOT}/lib/preamble.sh" hc-test > /dev/null 2>&1; '
                                'echo "UV=${UV_CACHE_DIR:-}"; echo "ROOT=${AMD_CI_CACHE_ROOT:-}"'],
                               env = {**{k: v for k, v in os.environ.items() if k != "UV_CACHE_DIR"}, **plain,
                                      "GITHUB_ENV": str(ghenv), "AMD_CI_CACHE_MIN_FREE_GIB": "0", "HOME": str(td / "home")},
                               capture_output = True, text = True)
            check("preamble.sh by default exports the root but no UV_CACHE_DIR",
                  "UV=\n" in r.stdout and "ROOT=" + str(td) in r.stdout, r.stdout + r.stderr)
    finally:
        hc.MIN_FREE_GIB = real_min
    ps = (ROOT / "lib" / "preamble.ps1").read_text(encoding = "utf-8")
    check("preamble.ps1 runs host_cache.py root and exports its lines",
          "host_cache.py" in ps and "root --github-env" in ps and "Set-Item -LiteralPath \"Env:" in ps)


def test_host_cache_torch_venv_builds_once_then_clones() -> None:
    print("\nhost cache torch-venv: built once under a lock, then hardlinked; an edited cache is rebuilt; no root = in place")
    import argparse as _ap
    hc = _load(ROOT / "lib" / "host_cache.py")
    builds = []

    def fake_build(python, dest, index, extra, spec):
        subprocess.run([python, "-m", "venv", "--without-pip", str(dest)], check = True)
        sp = hc.site_packages(dest)
        (sp / "faketorch").mkdir()
        (sp / "faketorch" / "__init__.py").write_text("V = 1\n", encoding = "utf-8")
        builds.append(str(dest))

    real_build = hc.build
    hc.build = fake_build
    try:
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            (td / "root").mkdir()
            env = {"AMD_CI_CACHE_ROOT": str(td / "root")}

            def args(dest, spec = "torch==2.11.0+rocm7.13.0"):
                return _ap.Namespace(python = sys.executable, dest = str(td / dest), index = "https://example.invalid/rocm/",
                                     extra_index = "https://pypi.org/simple", spec = spec, lock = None)
            how1 = hc.torch_venv(args("v1"), env)
            how2 = hc.torch_venv(args("v2"), env)
            f1 = hc.site_packages(td / "v2") / "faketorch" / "__init__.py"
            cached = [p for p in (td / "root" / "venvs").iterdir() if p.is_dir()]
            check("first job builds, second clones without building", (how1, how2, len(builds)) == ("built", "hit", 1),
                  f"{how1} {how2} {builds}")
            check("the build ran in a temp dir renamed into place", ".tmp-" in builds[0] and len(cached) == 1, str(builds))
            check("the clone hardlinks the cached files",
                  os.path.samefile(f1, hc.site_packages(cached[0]) / "faketorch" / "__init__.py"))
            r = subprocess.run([str(hc.venv_python(td / "v2")), "-c", "import faketorch, sys; print(faketorch.V, sys.prefix)"],
                               capture_output = True, text = True)
            check("the clone is a working venv of its own", r.returncode == 0 and r.stdout.startswith("1 ")
                  and str(td / "v2") in r.stdout, r.stdout + r.stderr)
            with open(f1, "a", encoding = "utf-8") as fh:            # a job edits a hardlinked file in place
                fh.write("V = 2\n")
            how3 = hc.torch_venv(args("v3"), env)
            check("a cached venv whose files changed is rebuilt", how3 == "built" and len(builds) == 2, how3)
            check("pinned specs key on themselves, unpinned ones also on the day",
                  hc.venv_key("p", "i", "", "torch==1", "", "d1") == hc.venv_key("p", "i", "", "torch==1", "", "d2")
                  and hc.venv_key("p", "i", "", "torch", "", "d1") != hc.venv_key("p", "i", "", "torch", "", "d2")
                  and hc.venv_key("p", "i", "", "torch==1", "", "d") != hc.venv_key("p", "i2", "", "torch==1", "", "d"))
            how4 = hc.torch_venv(args("v4"), {})
            check("no cache root: built in place, as before", how4 == "uncached" and builds[-1] == str(td / "v4"), how4)
            real_wait = hc.LOCK_WAIT_S
            hc.LOCK_WAIT_S = 0
            try:
                key = [p.name for p in (td / "root" / "venvs").iterdir() if p.is_dir()][0]
                with open(td / "root" / "venvs" / f"{key}.lock", "w", encoding = "utf-8") as fh:
                    fh.write("1 0\n")
                hc.torch_venv(args("v5", "torch==9"), env)            # another key: its own lock, builds
                with open(td / "root" / "venvs" / "x.lock", "w", encoding = "utf-8"):
                    pass
                f3 = hc.site_packages(td / "v3") / "faketorch" / "__init__.py"    # linked to the current cache
                with open(f3, "a", encoding = "utf-8") as fh:              # edited in place: forces a rebuild
                    fh.write("V = 3\n")
                how6 = hc.torch_venv(args("v6"), env)
                check("a build lock held by another job: built in place, never a failed job",
                      how6 == "uncached" and builds[-1] == str(td / "v6"), how6)
            finally:
                hc.LOCK_WAIT_S = real_wait
    finally:
        hc.build = real_build


def test_lint_requires_the_host_cache_for_torch_installs() -> None:
    print("\nlint E113: a torch install with no host cache before it; W108: torch installed outside torch-venv")
    lint = _load(ROOT / "lib" / "lint_workflow.py")

    def codes(yml: str) -> list[str]:
        with tempfile.NamedTemporaryFile("w", suffix = ".yml", delete = False, encoding = "utf-8") as fh:
            fh.write(yml)
        try:
            return [f[0] for f in lint.lint_workflow(Path(fh.name))]
        finally:
            Path(fh.name).unlink()

    tpl = (ROOT / "templates" / "workflow.yml").read_text(encoding = "utf-8")
    check("the shipped Linux template installs torch with the cache: no E113", "E113" not in codes(tpl), str(codes(tpl)))
    no_pre = tpl.replace('          source amd_ci/lib/preamble.sh "pr__PR__-gpu"\n', "          echo no preamble\n")
    check("E113: the gpu job's install.sh with its preamble removed", no_pre != tpl and "E113" in codes(no_pre))
    over = tpl.replace("    env:\n      # AOTriton", "    env:\n      UV_CACHE_DIR: /tmp/uv\n      # AOTriton", 1)
    check("E113: UV_CACHE_DIR pointed elsewhere in a job env", over != tpl and "E113" in codes(over))
    shell_over = tpl.replace('export UV_CACHE_DIR="${UV_CACHE_DIR:-$HOME/.cache/uv}"', 'export UV_CACHE_DIR="$HOME/.cache/uv"', 1)
    check("E113: a shell export that drops the inherited cache dir", shell_over != tpl and "E113" in codes(shell_over))
    wtpl = (ROOT / "templates" / "workflow_windows.yml").read_text(encoding = "utf-8")
    wno = wtpl.replace('          .\\amd_ci\\lib\\preamble.ps1 -Name "pr__PR__-windows"\n', "          Write-Host x\n") \
        .replace("          & $py -m pip install -q pytest pytest-asyncio pytest-timeout\n",
                 "          & $py -m pip install -q pytest pytest-asyncio pytest-timeout\n"
                 "          & $py -m pip install -q --no-deps torch==2.11.0\n")
    check("E113 + W108 on Windows: a raw torch install with no preamble", {"E113", "W108"} <= set(codes(wno)), str(codes(wno)))
    head = "on: push\njobs:\n  g:\n    runs-on: [self-hosted, Linux, strix-halo, devlab-dispatch]\n    steps:\n" \
           "      - run: source amd_ci/lib/preamble.sh g\n"
    nocache = head + "      - run: python3 -m pip install --no-cache-dir --no-deps torch\n"
    check("E113: --no-cache-dir on a torch install", "E113" in codes(nocache))
    venv = head + "      - run: python3 amd_ci/lib/host_cache.py torch-venv --python python3 --dest v --index i --spec torch\n"
    check("torch-venv after the preamble: neither E113 nor W108", not {"E113", "W108"} & set(codes(venv)), str(codes(venv)))
    check("torch-venv counts as torch for E110 (a later unpinned install is flagged)",
          "E110" in codes(venv + "      - run: v/bin/python -m pip install lpips\n"))
    with tempfile.TemporaryDirectory() as td:
        for extra in ([], ["--windows"], ["--windows", "--windows-studio"], ["--no-suites", "--probe", "bf16"],
                      ["--repo", "unslothai/unsloth-zoo"], ["--shared-gpu"]):
            out = Path(td) / f"o{len(list(Path(td).iterdir()))}"
            r = _scaffold(["--pr", "5", "--out", str(out), "--branch", "b", *extra])
            wf = out / ".github" / "workflows" / "b.yml"
            got = codes(wf.read_text(encoding = "utf-8")) if wf.is_file() else ["missing"]
            check(f"scaffold {' '.join(extra) or '(default)'}: no E113", r.returncode == 0 and "E113" not in got,
                  f"{got} {(r.stdout + r.stderr)[-300:]}")


def test_states_clone_borrows_the_host_cache_mirror() -> None:
    print("\nstates.py: a bare mirror in the host cache, made once, fetched after, the clone borrows its objects")
    states = _load(ROOT / "lib" / "states.py")
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        up = td / "up"

        def g(*a, cwd = None):
            return subprocess.run(["git", *a], cwd = cwd, capture_output = True, text = True, check = True).stdout.strip()
        g("init", "-q", "-b", "main", str(up))
        (up / "f.txt").write_text("one\n", encoding = "utf-8")
        g("add", "f.txt", cwd = up)
        g("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "one", cwd = up)
        (td / "root").mkdir()
        m = states.git_mirror(str(up), str(td / "root"))
        check("first use creates the mirror, garbage collection off", m is not None and (m / "HEAD").is_file()
              and g("-C", str(m), "config", "gc.auto") == "0")
        (up / "f.txt").write_text("two\n", encoding = "utf-8")
        g("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qam", "two", cwd = up)
        m2 = states.git_mirror(str(up), str(td / "root"))
        check("a later use fetches into the same mirror", m2 == m
              and g("-C", str(m), "rev-parse", "refs/heads/main") == g("-C", str(up), "rev-parse", "HEAD"))
        check("no cache root: no mirror", states.git_mirror(str(up), None) is None
              and states.git_mirror(str(up), str(td / "missing")) is None)
        check("the exclusive GPU job never creates one (unsloth is ~0.9 GB)",
              states.exclusive_gpu_job({"GITHUB_JOB": "gpu_batch"}) and not states.exclusive_gpu_job({"GITHUB_JOB": "suites"})
              and not states.exclusive_gpu_job({"GITHUB_JOB": "gpu", "AMD_CI_SHARED_GPU": "1"}))
        calls = []
        real_mirror, real_net = states.git_mirror, states.is_network_url
        states.git_mirror = lambda repo, root: m
        states.is_network_url = lambda repo: True
        real_run = states.subprocess.run

        def spy(cmd, *a, **k):
            calls.append(cmd)
            return real_run(cmd, *a, **k)
        states.subprocess.run = spy
        try:
            dest = states.clone(str(up), td / "repo")
        finally:
            states.git_mirror, states.is_network_url, states.subprocess.run = real_mirror, real_net, real_run
        alt = dest / ".git" / "objects" / "info" / "alternates"
        check("the clone takes --reference to the mirror instead of --filter",
              any("--reference" in c and str(m) in c and "--filter=blob:none" not in c for c in calls)
              and alt.is_file() and (dest / "f.txt").read_text(encoding = "utf-8") == "two\n", str(calls))


def test_push_queue_groups_slots_chains_and_packs() -> None:
    print("\npush_queue: per-OS job caps, per-group exclusivity, chained GPU jobs, matrix names, packing")
    q = _load(ROOT / "push_queue.py")
    check("default caps come from the runner counts", q.MAX_SHARED == {"linux": 24, "windows": 14}
          or bool(os.environ.get("AMD_CI_QUEUE_MAX_SHARED") or os.environ.get("AMD_CI_QUEUE_MAX_SHARED_LINUX")), str(q.MAX_SHARED))
    def T(i, mode, state = "waiting", os_ = "linux", created = 0.0, **kw):
        return {"id": i, "mode": mode, "state": state, "os": os_, "created": created, **kw}
    heavy = [T("a", "shared", "running", slots = 20), T("b", "shared", created = 1, slots = 3),
             T("c", "shared", created = 2, slots = 4), T("d", "shared", created = 3, slots = 1)]
    got = q.plan(heavy, now = 60)
    check("shared tickets are counted in runner jobs (20 running + 3 + 1 fit 24, 4 does not)", got == ["b", "d"], str(got))
    big = [T("x", "shared", slots = 30)]
    check("a ticket larger than the cap still goes when nothing is in flight", q.plan(big) == ["x"])
    groups = [T("l", "exclusive", "pushed", group = "amd-ci-gfx1151-gpu"),
              T("w", "exclusive", os_ = "windows", created = 1, group = "amd-ci-gfx1151-gpu-windows"),
              T("l2", "exclusive", created = 2, group = "amd-ci-gfx1151-gpu")]
    check("a Linux exclusive waiter does not block the Windows group", q.plan(groups) == ["w"], str(q.plan(groups)))

    with tempfile.TemporaryDirectory() as td:
        d = Path(td) / "w"
        (d / ".github" / "workflows").mkdir(parents = True)
        (d / ".github" / "workflows" / "x.yml").write_text(
            "on: push\njobs:\n  win:\n    name: Windows GPU\n    runs-on: [self-hosted, Windows, strix-halo, devlab-dispatch]\n"
            "    concurrency:\n      group: amd-ci-gfx1151-gpu-windows\n      cancel-in-progress: false\n"
            "    steps:\n      - run: echo\n  ctl:\n    runs-on: [self-hosted, Linux, strix-halo, devlab-dispatch]\n"
            "    steps:\n      - run: echo\n", encoding = "utf-8")
        check("a Windows-group workflow is exclusive, on Windows", q.workflow_traits(d) == ("exclusive", "windows"))
        check("its group is the Windows one", q.workflow_group(d) == "amd-ci-gfx1151-gpu-windows", str(q.workflow_group(d)))
        check("and its GPU job is known by name", q.group_jobs(d) == ["Windows GPU"], str(q.group_jobs(d)))
        check("slots count the jobs on the ticket's OS", q.workflow_slots(d, "windows") == 1)

    t = T("c", "exclusive", "pushed", gpu_jobs = ["Trial", "Cells"])
    q.apply_run(t, {"databaseId": 9, "status": "in_progress"}, None,
                [{"name": "Trial", "status": "in_progress", "steps": []}])
    check("a chained run is not running while its second GPU job has not started", t["state"] == "pushed", str(t))
    q.apply_run(t, {"databaseId": 9, "status": "in_progress"}, None,
                [{"name": "Trial", "status": "completed", "conclusion": "success", "steps": [{"conclusion": "success"}]},
                 {"name": "Cells", "status": "in_progress", "steps": []}])
    check("it is running once every GPU job has started", t["state"] == "running", str(t))
    m = T("m", "exclusive", "pushed", gpu_jobs = ["PR ${{ matrix.pr }} GPU"])
    q.apply_run(m, {"databaseId": 10, "status": "in_progress"}, None,
                [{"name": "PR 5 GPU", "status": "completed", "conclusion": "cancelled", "steps": []}])
    check("templated job names still match (an eviction is seen)", m["state"] == "waiting", str(m))

    key = json.dumps(["linux", []])
    tickets = [T("p1", "exclusive", created = 1, pack_key = key, user = "u", branch = "b1"),
               T("p2", "exclusive", created = 2, pack_key = key, user = "u", branch = "b2"),
               T("p3", "exclusive", created = 3, pack_key = json.dumps(["linux", ["--no-suites"]]), user = "u", branch = "b3")]
    pushed = []

    def fake_pack(members):
        return {"id": "pk", "dir": "/nonexistent", "branch": "amd-ci-pack-x", "mode": "exclusive", "os": "linux",
                "state": "waiting", "created": 1, "members": [x["id"] for x in members], "user": "u"}

    def fake_push(tk):
        pushed.append(tk["id"])
        tk["state"] = "pushed"
        return True
    q.dispatch(tickets, push_fn = fake_push, pack_fn = fake_pack)
    by = {x["id"]: x for x in tickets}
    check("two compatible exclusive waiters are pushed as ONE pack", pushed == ["pk"], str(pushed))
    check("its members are packed, an incompatible one keeps waiting",
          by["p1"]["state"] == by["p2"]["state"] == "packed" and by["p3"]["state"] == "waiting", str(tickets))
    by["pk"].update(state = "done", conclusion = "success", run_id = 77)
    q.sync_packed(tickets)
    check("members finish with the pack's conclusion and run", by["p1"]["state"] == "done" and by["p2"]["run_id"] == 77)
    tickets2 = [T("r1", "exclusive", "packed", pack_id = "gone", pack_key = key)]
    q.sync_packed(tickets2)
    check("a member whose pack vanished goes back to waiting, unpacked",
          tickets2[0]["state"] == "waiting" and not tickets2[0]["pack_key"])

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        members = []
        for k, pr in enumerate((31, 32), 1):
            r = _scaffold(["--pr", str(pr), "--probe", "bf16", "--no-suites", "--out", str(td / f"m{k}"), "--branch", f"m{k}"])
            spec = json.loads((td / f"m{k}" / "amd_ci_batch.json").read_text(encoding = "utf-8")) if r.returncode == 0 else {}
            members.append({"id": f"id{k}", "dir": str(td / f"m{k}"), "branch": f"m{k}", "os": "linux", "created": k,
                            "spec": spec, "user": "u", "group": "amd-ci-gfx1151-gpu"})
        check("a single-target exclusive branch is packable", all(m["spec"].get("packable") for m in members))
        pack = q.make_pack(members)
        text = "".join(p.read_text(encoding = "utf-8") for p in (Path(pack["dir"]) / ".github" / "workflows").glob("*.yml")) \
            if pack else ""
        check("make_pack scaffolds one gpu_batch branch holding both PRs",
              pack is not None and "gpu_batch:" in text and "Differential (q1, PR 31)" in text and "Differential (q2, PR 32)" in text
              and "--no-suites" in json.dumps(members[0]["spec"]["globals_argv"]) and "suites_" not in text,
              (text[:200] if text else "no pack"))
        check("the pack ticket is exclusive with its GPU job named", pack is not None and pack["mode"] == "exclusive"
              and pack["gpu_jobs"] and q.check_dir(Path(pack["dir"])) is None, str(pack)[:300])


def test_base_arm_imports_the_base_tree() -> None:
    print("\ndifferential: each state's checkout goes first on PYTHONPATH; a leaked tree is INCONCLUSIVE")
    diff = _load(ROOT / "lib" / "differential.py")
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        for name in ("base", "head"):
            (td / name / "mypkg").mkdir(parents = True)
            (td / name / "mypkg" / "__init__.py").write_text(f"WHO = {name!r}\n", encoding = "utf-8")
        probe = td / "probe.py"
        probe.write_text("import argparse, json\nap = argparse.ArgumentParser()\n"
                         "ap.add_argument('--state'); ap.add_argument('--checkout'); ap.add_argument('--out')\n"
                         "a = ap.parse_args()\nimport mypkg\n"
                         "open(a.out, 'w', encoding='utf-8').write(json.dumps({'who': mypkg.WHO}))\n", encoding = "utf-8")
        out = td / "out"
        out.mkdir()
        saved = os.environ.get("PYTHONPATH")
        # The head tree already importable (what an editable install of the head amounts to).
        os.environ["PYTHONPATH"] = str(td / "head")
        try:
            obs = diff.run_probe(probe, "base", str(td / "base"), out, sys.executable, [])
        finally:
            if saved is None:
                os.environ.pop("PYTHONPATH", None)
            else:
                os.environ["PYTHONPATH"] = saved
        check("the base probe imports the BASE tree although the head is installed", obs.get("who") == "base", str(obs))
        check("its import origin is recorded under the base checkout",
              str(td / "base") in str((obs.get("_import_origins") or {}).get("mypkg")) and not obs.get("_wrong_tree"), str(obs))

    class Crit:
        MODE = "regression"
        head_is_worse = staticmethod(lambda b, h: (False, ""))
    v, why = diff._decide(Crit, {"base": {"_wrong_tree": ["unsloth"]}, "head": {}}, [])
    check("a state that imported another tree is INCONCLUSIVE, not NO_REGRESSION", v == "INCONCLUSIVE" and "unsloth" in why, f"{v}: {why}")


def test_bf16_probe_is_judged_on_what_it_computed() -> None:
    print("\nbf16 criteria: ROCm + gfx1151 + bf16 output + finite LoRA step near fp32 + unsloth from this tree")
    c = _load(ROOT / "criteria" / "bf16_no_regression.py")
    good = {"torch": "2.11.0+rocm7.13.0", "hip": "7.13", "gpu_available": True, "arch": "gfx1151",
            "matmul": {"dtype": "torch.bfloat16", "device": "cuda:0", "finite": True, "rel_err_vs_fp32": 0.003},
            "lora_bf16": {"param_dtype": "torch.bfloat16", "finite": True, "loss0": 2.02, "loss1": 2.0},
            "lora_fp32": {"param_dtype": "torch.float32", "finite": True, "loss0": 2.021, "loss1": 2.001},
            "lora_loss_rel_gap": 1e-4, "lora_grad_rel_gap": 5e-3, "checkout": "/w/base", "checkout_ships_unsloth": True,
            "unsloth_mode": "auto", "unsloth_file": "/w/base/unsloth/__init__.py", "unsloth_bf16_supported": True}
    check("a good gfx1151 observation has no problems", c.problems(good) == [], str(c.problems(good)))
    cpu = dict(good, matmul = dict(good["matmul"], device = "cpu"))
    check("a matmul that ran on the CPU is caught", any("not the GPU" in p for p in c.problems(cpu)))
    cuda = dict(good, hip = None)
    check("a CUDA / CPU torch is not ROCm", any("ROCm" in p for p in c.problems(cuda)))
    arch = dict(good, arch = "gfx1100")
    check("another arch is caught", any("gfx1151" in p for p in c.problems(arch)))
    fp32 = dict(good, matmul = dict(good["matmul"], dtype = "torch.float32"))
    check("a matmul that silently ran in fp32 is caught", any("returned torch.float32" in p for p in c.problems(fp32)))
    nan = dict(good, lora_bf16 = dict(good["lora_bf16"], finite = False))
    check("a non-finite LoRA loss is caught", any("not finite" in p for p in c.problems(nan)))
    leak = dict(good, unsloth_file = "/w/head/unsloth/__init__.py")
    check("unsloth imported from the other tree is caught", any("not from this checkout" in p for p in c.problems(leak)))
    nobf = dict(good, unsloth_bf16_supported = False)
    check("is_bfloat16_supported() False is caught", any("is_bfloat16_supported" in p for p in c.problems(nobf)))
    check("--unsloth skip ignores unsloth", c.problems(dict(good, unsloth_mode = "skip", unsloth_error = "x")) == [])
    diff = _load(ROOT / "lib" / "differential.py")
    gates = c.gates({"base": good, "head": fp32})
    v, why = diff._decide(c, {"base": good, "head": fp32}, gates)
    check("head computing fp32 where base computed bf16 is a REGRESSION", v == "REGRESSION", f"{v}: {why}")
    gates = c.gates({"base": nobf, "head": nobf})
    v, _ = diff._decide(c, {"base": nobf, "head": nobf}, gates)
    check("both states broken alike is INCONCLUSIVE (a broken setup), not NO_REGRESSION", v == "INCONCLUSIVE", v)
    gates = c.gates({"base": good, "head": good})
    v, _ = diff._decide(c, {"base": good, "head": good}, gates)
    check("both good is NO_REGRESSION", v == "NO_REGRESSION", v)


def test_batch_summary_fails_on_a_missing_target() -> None:
    print("\nbatch_summary: one verdict per target; a target with none fails the job")
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        (td / "t1" / "gpu").mkdir(parents = True)
        (td / "t1" / "gpu" / "verdict.json").write_text(json.dumps({"verdict": "NO_REGRESSION", "why": "ok"}), encoding = "utf-8")
        r = subprocess.run([sys.executable, str(ROOT / "lib" / "batch_summary.py"), "--out-root", str(td), "t1=1", "t2=2"],
                           capture_output = True, text = True, env = {k: v for k, v in os.environ.items() if k != "GITHUB_STEP_SUMMARY"})
        rows = json.loads((td / "batch_summary.json").read_text(encoding = "utf-8")) if (td / "batch_summary.json").is_file() else []
        check("t2 without a verdict fails the batch", r.returncode == 1 and [x["verdict"] for x in rows] == ["NO_REGRESSION", "MISSING"],
              r.stdout[-300:])
        (td / "t2" / "gpu").mkdir(parents = True)
        (td / "t2" / "gpu" / "verdict.json").write_text(json.dumps({"verdict": "REGRESSION", "why": "x"}), encoding = "utf-8")
        r = subprocess.run([sys.executable, str(ROOT / "lib" / "batch_summary.py"), "--out-root", str(td), "t1=1", "t2=2"],
                           capture_output = True, text = True, env = {k: v for k, v in os.environ.items() if k != "GITHUB_STEP_SUMMARY"})
        check("a finding (REGRESSION) is a result: the batch stays green", r.returncode == 0, r.stdout[-300:])
    gate = _load(ROOT / "lib" / "gate.py")
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        for n, v in (("0", 0), ("1", 110501)):
            (td / n).mkdir()
            (td / n / "properties").write_text(f"gfx_target_version {v}\n", encoding = "utf-8")
        check("the host-only gate reads gfx1151 from KFD (CPU nodes skipped)", gate.kfd_archs(td) == ["gfx1151"], str(gate.kfd_archs(td)))


def test_review_1118_fixes() -> None:
    print("\nreview #1118: batch failure isolation, YAML exclusivity, packing equivalence, cleanup bounds, lint scope, NaN")
    import yaml
    q = _load(ROOT / "push_queue.py")
    lint = _load(ROOT / "lib" / "lint_workflow.py")
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        # 1 / 4 / 26: per-target resolve isolation, setup gate, checkouts outside out/
        r = _scaffold(["--pr", "11,12,13", "--probe", "bf16", "--no-suites", "--out", str(td / "b"), "--branch", "bb"])
        doc = yaml.safe_load((td / "b" / ".github" / "workflows" / "bb.yml").read_text(encoding = "utf-8")) if r.returncode == 0 else {}
        steps = ((doc.get("jobs") or {}).get("gpu_batch") or {}).get("steps") or []
        by = {str(st.get("name")): st for st in steps}
        res = [st for n, st in by.items() if n.startswith("Resolve states (")]
        check("#1 each Resolve may fail alone (id + continue-on-error + !cancelled)",
              len(res) == 3 and all(st.get("continue-on-error") is True and st.get("id") and "!cancelled()" in st.get("if", "")
                                    for st in res), str(res)[:300])
        sel = next((st for n, st in by.items() if n.startswith("Select the setup checkout")), {})
        check("#1 setup uses the first target that resolved (outcomes, not a fixed target)",
              "steps.resolve_2.outcome" in json.dumps(sel.get("env")) and "AMD_CI_BOOTSTRAP" in str(sel.get("run")))
        env_step = by.get("Environment and real gate") or {}
        check("#1 the install reads $AMD_CI_BOOTSTRAP", "$AMD_CI_BOOTSTRAP/states/head" in str(env_step.get("run")))
        diffs = [st for n, st in by.items() if n.startswith("Differential (")]
        check("#4 every Differential requires setup_ready and its own resolve",
              len(diffs) == 3 and all("steps.setup_ready.outcome == 'success'" in st["if"] and "steps.resolve_" in st["if"]
                                      for st in diffs), str([d.get("if") for d in diffs]))
        names = [str(st.get("name")) for st in steps]
        check("#4 setup_ready comes after the setup check and before the first Differential",
              names.index("Shared setup ready") > names.index("AMD setup check (bf16, unsloth)")
              and names.index("Shared setup ready") < names.index(diffs[0]["name"]) if diffs and "Shared setup ready" in names else False)
        runs = json.dumps(steps)
        check("#26 checkouts under targets/<label>, outside out/", "targets/t1" in runs and "--root \\\"$AMD_CI_WORK/t1\\\"" not in runs)
        r = _scaffold(["--batch", str(td / "lbl.json"), "--out", str(td / "l")]) if (td / "lbl.json").write_text(
            json.dumps([{"pr": 1, "label": "out"}, {"pr": 2}]), encoding = "utf-8") else None
        check("#26 a reserved label is refused", r is not None and r.returncode != 0 and "reserved" in (r.stdout + r.stderr))
        # 13: windows-studio keeps the NVIDIA step; 7/8/11/27: shared preclean + installer failure
        r = _scaffold(["--pr", "5", "--windows", "--windows-studio", "--spoof-nvidia", "--out", str(td / "w"), "--branch", "bw"])
        wtext = (td / "w" / ".github" / "workflows" / "bw.yml").read_text(encoding = "utf-8") if r.returncode == 0 else ""
        check("#13 --windows-studio keeps the NVIDIA identity step", "nvidia_identity.py" in wtext, (r.stdout + r.stderr)[-200:])
        check("#11 a failed install.ps1 fails the step", "if ($irc -ne 0)" in wtext)
        check("#7/#27 Studio pre-clean uses the bounded script (no -like wildcard)",
              "windows_preclean.ps1" in wtext and '-like "$_*"' not in wtext)
        r = _scaffold(["--pr", "5", "--windows", "--out", str(td / "w2"), "--branch", "bw2"])
        w2 = (td / "w2" / ".github" / "workflows" / "bw2.yml").read_text(encoding = "utf-8") if r.returncode == 0 else ""
        check("#8 the plain Windows venv uses it too", "windows_preclean.ps1" in w2 and '-like "$_*"' not in w2)
        ps = (ROOT / "lib" / "windows_preclean.ps1").read_text(encoding = "utf-8")
        check("#7 preclean compares with a trailing separator, keeps ancestors and waits",
              "+ '\\'" in ps and "StartsWith" in ps and "ParentProcessId" in ps and "Start-Sleep" in ps)
        # 2: exclusivity from parsed YAML
        d = td / "inline"
        (d / ".github" / "workflows").mkdir(parents = True)
        (d / ".github" / "workflows" / "x.yml").write_text(
            "on: push\njobs:\n  g:\n    name: G\n    runs-on: [self-hosted, Linux, strix-halo, devlab-dispatch]\n"
            "    concurrency: {group: AMD-CI-gfx1151-gpu, cancel-in-progress: false}  # held\n"
            "    steps:\n      - run: echo\n", encoding = "utf-8")
        check("#2 inline / commented / upper-case group is exclusive", q.workflow_traits(d) == ("exclusive", "linux")
              and q.group_jobs(d) == ["G"], str(q.workflow_traits(d)))
    # 5: partial listing keeps the reservation
    t = {"id": "e", "mode": "exclusive", "state": "pushed", "os": "linux", "created": 0, "gpu_jobs": ["GPU"]}
    q.apply_run(t, {"databaseId": 1, "status": "in_progress"}, None, [{"name": "suites", "status": "in_progress"}])
    check("#5 a suites-only listing keeps an exclusive ticket pushed", t["state"] == "pushed", str(t))
    q.apply_run(t, {"databaseId": 1, "status": "in_progress"}, None, None)
    check("#5 a failed jobs lookup keeps it pushed", t["state"] == "pushed", str(t))
    s_ = {"id": "s", "mode": "shared", "state": "pushed", "os": "linux", "created": 0}
    q.apply_run(s_, {"databaseId": 2, "status": "in_progress"}, None, None)
    check("#5 a shared ticket still runs on the run status", s_["state"] == "running")
    # 6 / 18 / 34: remote + group, push before mark, opt-in
    key = "k"
    T = [{"id": "a", "mode": "exclusive", "state": "waiting", "os": "linux", "created": 1, "pack_key": key, "user": "u",
          "branch": "a", "remote": "r1"},
         {"id": "b", "mode": "exclusive", "state": "waiting", "os": "linux", "created": 2, "pack_key": key, "user": "u",
          "branch": "b", "remote": "r2"}]
    check("#6 a different remote is never a pack mate", q.pack_mates(T[0], T) == [])
    T[1]["remote"] = "r1"
    pushed = []

    def fail_push(tk):
        pushed.append(tk["id"])
        return tk["id"] != "pk"
    q.dispatch(T, push_fn = fail_push, pack_fn = lambda ms: {"id": "pk", "dir": "/x", "branch": "p", "mode": "exclusive",
                                                             "os": "linux", "state": "waiting", "created": 1, "user": "u"})
    check("#18 a pack whose push fails marks no member packed; the ticket goes alone",
          pushed[:2] == ["pk", "a"] and T[0]["state"] != "packed" and T[1]["state"] != "packed"
          # the refused pack stays as a finished ticket, so _save() can never read back its provisional
          # `pushed` reservation from disk (review 1118 final #8)
          and all(x["state"] == "done" and x["conclusion"] == "push_failed" for x in T if x["id"] == "pk"),
          f"{pushed} {T}")
    pq = (ROOT / "push_queue.py").read_text(encoding = "utf-8")
    check("#34 packing is the default; `submit --no-pack` opts a ticket out",
          '"--no-pack"' in pq and 'default = True' in pq and "pack_blockers(d, spec, mode, bool(a.pack), long_t)" in pq
          and 'return ["submitted with --no-pack"]' in pq and 'return ["AMD_CI_QUEUE_AUTOPACK=0 on this host"]' in pq)

    # Packing is the default now: mates must share the owner (user/workspace) and OS, never carry a long
    # ticket, and stay under the long cap together.
    base = {"mode": "exclusive", "state": "waiting", "os": "linux", "pack_key": "k", "user": "u", "remote": "r1"}
    P = [{**base, "id": "p0", "created": 1, "branch": "p0", "dir": "/mnt/x/u/workspace_1/ci/p0"},
         {**base, "id": "p1", "created": 2, "branch": "p1", "dir": "/mnt/x/u/workspace_1/ci/p1"},
         {**base, "id": "p2", "created": 3, "branch": "p2", "dir": "/mnt/x/u/workspace_2/ci/p2"},
         {**base, "id": "p3", "created": 4, "branch": "p3", "dir": "/mnt/x/u/workspace_1/ci/p3", "os": "windows"},
         {**base, "id": "p4", "created": 5, "branch": "p4", "dir": "/mnt/x/u/workspace_1/ci/p4", "long": True},
         {**base, "id": "p5", "created": 6, "branch": "p5", "dir": "/mnt/x/u/workspace_1/ci/p5", "est_min": 140},
         {**base, "id": "p6", "created": 7, "branch": "p6", "dir": "/mnt/x/u/workspace_1/ci/p6", "est_min": 20}]
    P[0]["est_min"] = 30
    got = [w["id"] for w in q.pack_mates(P[0], P)]
    check("auto-pack: same owner and OS only, no --long, est-min summed under the cap", got == ["p1", "p6"], str(got))
    check("auto-pack: a --no-pack ticket (no pack key) has no mates", q.pack_mates({**P[0], "pack_key": None}, P) == [])
    src = (ROOT / "push_queue.py").read_text(encoding = "utf-8")
    check("auto-pack: AMD_CI_QUEUE_AUTOPACK=0 turns it off host wide", 'AMD_CI_QUEUE_AUTOPACK' in src and q.AUTOPACK in (True, False))
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        members = []
        for k, pr in enumerate((41, 42), 1):
            _scaffold(["--pr", str(pr), "--probe", "bf16", "--no-suites", "--out", str(td / f"m{k}"), "--branch", f"m{k}"])
            members.append({"id": f"i{k}", "dir": str(td / f"m{k}"), "branch": f"m{k}", "os": "linux", "created": k,
                            "spec": json.loads((td / f"m{k}" / "amd_ci_batch.json").read_text(encoding = "utf-8")),
                            "user": "u", "group": "amd-ci-gfx1151-gpu"})
        check("#3 an untouched scaffold regenerates exactly", q.regenerates_exactly(members[0]))
        wf = td / "m2" / ".github" / "workflows" / "m2.yml"
        wf.write_text(wf.read_text(encoding = "utf-8").replace("timeout-minutes: 120", "timeout-minutes: 90"), encoding = "utf-8")
        check("#3 an edited dir does not", not q.regenerates_exactly(members[1]))
        check("#3 make_pack refuses to pack it", q.make_pack(members) is None)
    # 9 / 19: E110 per command, GITHUB_ENV next step only
    def codes(yml: str) -> list[str]:
        with tempfile.NamedTemporaryFile("w", suffix = ".yml", delete = False, encoding = "utf-8") as fh:
            fh.write(yml)
        try:
            return [f[0] for f in lint.lint_workflow(Path(fh.name))]
        finally:
            Path(fh.name).unlink()
    head = ("on: push\njobs:\n  g:\n    runs-on: [self-hosted, Linux, strix-halo, devlab-dispatch]\n    steps:\n"
            "      - run: |\n          pip install torch==2.11.0+rocm7.13.0\n")
    check("#9 one `-c` install does not cover a later bare install",
          "E110" in codes(head + "          pip install -c c.txt lpips\n          pip install datasets\n"))
    check("#9 `python -c` is no constraint", "E110" in codes(head + "          python -c 'print(1)' && pip install datasets\n"))
    check("#19 constraints.py --github-env does not cover the same step",
          "E110" in codes(head + "          python lib/constraints.py --out c.txt --github-env\n          pip install datasets\n"))
    check("#19 but it covers the next step",
          "E110" not in codes(head + "          python lib/constraints.py --out c.txt --github-env\n"
                              "      - run: pip install datasets\n"))
    check("#19 an export covers the current step",
          "E110" not in codes(head + "          python lib/constraints.py --out c.txt --github-env\n"
                              "          export PIP_CONSTRAINT=c.txt\n          pip install datasets\n"))
    # 28-33: NaN / missing values and verdict-less objects
    c = _load(ROOT / "criteria" / "bf16_no_regression.py")
    good = {"hip": "7", "gpu_available": True, "arch": "gfx1151", "torch": "t",
            "matmul": {"dtype": "torch.bfloat16", "device": "cuda:0", "finite": True, "rel_err_vs_fp32": 0.003},
            "lora_bf16": {"param_dtype": "torch.bfloat16", "finite": True, "loss0": 2.0, "loss1": 1.9},
            "lora_fp32": {"finite": True, "loss0": 2.0, "loss1": 1.9}, "lora_loss_rel_gap": 1e-4, "lora_grad_rel_gap": 1e-3}
    check("baseline good", c.problems(good) == [], str(c.problems(good)))
    nan = float("nan")
    check("#28 missing matmul error fails", c.problems(dict(good, matmul = {k: v for k, v in good["matmul"].items() if k != "rel_err_vs_fp32"})) != [])
    check("#28 NaN matmul error fails", c.problems(dict(good, matmul = dict(good["matmul"], rel_err_vs_fp32 = nan))) != [])
    check("#29 NaN loss gap fails", c.problems(dict(good, lora_loss_rel_gap = nan)) != [])
    check("#30 NaN grad gap fails", c.problems(dict(good, lora_grad_rel_gap = nan)) != [])
    probe = (ROOT / "probes" / "bf16_probe.py").read_text(encoding = "utf-8")
    check("#32 the probe checks each grad gap before max()", "all(math.isfinite(g) for g in gaps)" in probe)
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        (td / "t1" / "gpu").mkdir(parents = True)
        (td / "t1" / "gpu" / "verdict.json").write_text("{}", encoding = "utf-8")
        env = {k: v for k, v in os.environ.items() if k != "GITHUB_STEP_SUMMARY"}
        r = subprocess.run([sys.executable, str(ROOT / "lib" / "batch_summary.py"), "--out-root", str(td), "t1=1"],
                           capture_output = True, text = True, env = env)
        check("#31 a verdict-less object fails the batch", r.returncode == 1, r.stdout[-200:])
        r = subprocess.run([sys.executable, str(ROOT / "lib" / "announce.py"), str(td / "t1" / "gpu")],
                           capture_output = True, text = True, env = env)
        check("#33 announce fails on it too", r.returncode == 1, r.stdout[-200:])
    # 10 / 21: cleanup ownership and root bounds
    cl = _load(ROOT / "lib" / "cleanup.py")
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        work = td / "runner_temp" / "job"
        work.mkdir(parents = True)
        sib = td / "runner_temp" / "job-other"
        sib.mkdir()
        procs = td / "proc"
        for pid, cwd in (("101", work / "x"), ("102", sib), ("103", td)):
            (procs / pid).mkdir(parents = True)
            (work / "x").mkdir(exist_ok = True)
            os.symlink(cwd, procs / pid / "cwd")
            (procs / pid / "cmdline").write_bytes(b"tail\0" + str(work / "log").encode())
        got = sorted(p for p, _ in cl.leftovers(str(work), procs))
        check("#10 only a process whose cwd is inside the root (by a real boundary) is ours", got == [101], str(got))
        saved = {k: os.environ.get(k) for k in ("RUNNER_TEMP", "AMD_CI_WORK")}
        try:
            os.environ["RUNNER_TEMP"] = str(td / "runner_temp")
            os.environ.pop("AMD_CI_WORK", None)
            check("#21 the job dir under RUNNER_TEMP is accepted", cl.managed_root(str(work)) == os.path.realpath(work))
            check("#21 RUNNER_TEMP itself is refused", cl.managed_root(str(td / "runner_temp")) is None)
            check("#21 a dir outside RUNNER_TEMP is refused", cl.managed_root(str(td)) is None)
            os.environ["AMD_CI_WORK"] = str(sib)
            check("#21 a root that is not $AMD_CI_WORK is refused", cl.managed_root(str(work)) is None)
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
    src = (ROOT / "lib" / "cleanup.py").read_text(encoding = "utf-8")
    check("#22 signals go through pidfds with ownership rechecked", "pidfd_send_signal" in src and "owned_by(Path(f\"/proc/{pid}\")" in src)


def test_import_audit_sees_the_probes_real_imports() -> None:
    print("\ndifferential: the import audit runs inside the probe's processes and covers every state's packages")
    diff = _load(ROOT / "lib" / "differential.py")
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        for name in ("base", "head"):
            (td / name / "mypkg").mkdir(parents = True)
            (td / name / "mypkg" / "__init__.py").write_text(f"WHO = {name!r}\n", encoding = "utf-8")
        (td / "head" / "newpkg").mkdir()
        (td / "head" / "newpkg" / "__init__.py").write_text("X = 1\n", encoding = "utf-8")
        probe = td / "probe.py"
        # #14: the probe itself rewires sys.path to the head before importing (a resolver outside it would miss this)
        probe.write_text("import argparse, json, sys, subprocess\nap = argparse.ArgumentParser()\n"
                         "ap.add_argument('--state'); ap.add_argument('--checkout'); ap.add_argument('--out'); ap.add_argument('--mode')\n"
                         "a = ap.parse_args()\n"
                         f"if a.mode == 'swap': sys.path.insert(0, {str(td / 'head')!r})\n"
                         "if a.mode == 'child': subprocess.run([sys.executable, '-c', 'import newpkg'])\n"
                         "import mypkg\nopen(a.out, 'w', encoding='utf-8').write(json.dumps({'who': mypkg.WHO}))\n",
                         encoding = "utf-8")
        out = td / "out"
        out.mkdir()
        cks = {"base": str(td / "base"), "head": str(td / "head")}
        watched = ["mypkg", "newpkg"]
        o = diff.run_probe(probe, "base", cks["base"], out, sys.executable, ["--mode", "swap"], watched, cks)
        check("#14 a probe that re-points sys.path at the head is caught", o.get("_wrong_tree") == ["mypkg"], str(o))
        saved = os.environ.get("PYTHONPATH")
        os.environ["PYTHONPATH"] = str(td / "head")
        try:
            o = diff.run_probe(probe, "base", cks["base"], out, sys.executable, ["--mode", "child"], watched, cks)
        finally:
            if saved is None:
                os.environ.pop("PYTHONPATH", None)
            else:
                os.environ["PYTHONPATH"] = saved
        check("#16 a head-only package imported in the base (in a child process) is caught",
              "newpkg" in (o.get("_wrong_tree") or []) and o.get("who") == "base", str(o))
        o = diff.run_probe(probe, "base", cks["base"], out, sys.executable, ["--mode", "plain"], watched, cks)
        check("a clean base run is clean", not o.get("_wrong_tree") and not o.get("_origin_check_failed"), str(o))
        check("#20 no audit record vetoes the evidence",
              diff.judge_origins(None, watched, cks["base"], "base", cks).get("_origin_check_failed"))

    class Crit:
        MODE = "regression"
        head_is_worse = staticmethod(lambda b, h: (False, ""))
    v, _ = diff._decide(Crit, {"base": {"_origin_check_failed": "x"}, "head": {}}, [])
    check("#20 a failed audit is INCONCLUSIVE", v == "INCONCLUSIVE", v)


def test_review_1118_round2() -> None:
    print("\nreview #1118 round 2: E110 scope, queue accounting, audit completeness, diffusion parity, P2s")
    q = _load(ROOT / "push_queue.py")
    lint = _load(ROOT / "lib" / "lint_workflow.py")

    def codes(yml: str) -> list[str]:
        with tempfile.NamedTemporaryFile("w", suffix = ".yml", delete = False, encoding = "utf-8") as fh:
            fh.write(yml)
        try:
            return [f[0] for f in lint.lint_workflow(Path(fh.name))]
        finally:
            Path(fh.name).unlink()
    head = ("on: push\njobs:\n  g:\n    runs-on: [self-hosted, Linux, strix-halo, devlab-dispatch]\n    steps:\n"
            "      - run: pip install torch==2.11.0+rocm7.13.0\n")
    check("r2#6 a step env PIP_CONSTRAINT does not cover the next step",
          "E110" in codes(head + "      - env: {PIP_CONSTRAINT: c.txt}\n        run: pip install a\n      - run: pip install b\n"))
    check("r2#6 but covers its own step",
          "E110" not in codes(head + "      - env: {PIP_CONSTRAINT: c.txt}\n        run: pip install a\n"))
    check("r2#7 a shell export does not cover the next step",
          "E110" in codes(head + "      - run: |\n          export PIP_CONSTRAINT=c.txt\n          pip install a\n"
                          "      - run: pip install b\n"))
    sys.path.insert(0, str(ROOT.parent / "diffusion_bench"))
    sys.path.insert(0, str(ROOT.parent / "diffusion_bench" / "amd"))
    try:
        GW = _load(ROOT.parent / "diffusion_bench" / "amd" / "gen_workflow.py")
        lin = GW.render_linux({"branch": "amd-ci-x", "jobs": [{"id": "t0_trial", "spec": "p.json", "trial": True},
                                                             {"id": "m1_cells", "spec": "p.json"}]}, "0" * 40, "v0.0.0")
    finally:
        del sys.path[:2]
    with tempfile.NamedTemporaryFile("w", suffix = ".yml", delete = False, encoding = "utf-8") as fh:
        fh.write(lin)
    got = [f for f in lint.lint_workflow(Path(fh.name)) if f[0].startswith("E") or f[0] == "W105"]
    Path(fh.name).unlink()
    check("r2#1/#2 the two-job diffusion plan lints clean (no E110 / W105)", not got, str(got)[:300])
    check("r2#3 Linux diffusion teardown uses cleanup.py", "amd_ci/lib/cleanup.py" in lin and "kill -$sig" not in lin)
    check("r2#21 the rock baseline is exported only after every check",
          'if [ -n "$selected" ]' in lin and "torch.version.hip and torch.cuda.is_available()" in lin)
    check("r2#4 Windows diffusion teardown uses the bounded preclean", "windows_preclean.ps1\" -CurrentJobOnly" in GW.STOP_PS
          and "CommandLine" not in GW.STOP_PS)
    probe = (ROOT.parent / "diffusion_bench" / "amd" / "diffusion_probe.py").read_text(encoding = "utf-8")
    check("r2#13/#17 the probe-managed baseline pins torch and requires HIP + a device",
          '"-c", pinfile' in probe and "torch.version.hip and torch.cuda.is_available() else 1" in probe)
    ss = (ROOT.parent / "diffusion_bench" / "setup_studio.py").read_text(encoding = "utf-8")
    check("r2#16 the Studio shim keeps the audit site and the measured checkout", "AMD_CI_AUDIT_SITE" in ss and "AMD_CI_CHECKOUT" in ss)

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)

        def wf(name, text):
            d = td / name
            (d / ".github" / "workflows").mkdir(parents = True)
            (d / ".github" / "workflows" / "x.yml").write_text(text, encoding = "utf-8")
            return d
        d = wf("map", "on: push\njobs:\n" + "".join(
            f"  w{i}:\n    runs-on: {{labels: [self-hosted, Windows, strix-halo, devlab-dispatch]}}\n    steps: [{{run: echo}}]\n"
            for i in range(3)))
        check("r2#5 mapping-form runs-on counts every job", q.workflow_slots(d, "windows") == 3, str(q.workflow_slots(d, "windows")))
        d = wf("inc", "on: push\njobs:\n  a:\n    runs-on: [self-hosted, Linux]\n    strategy:\n      matrix:\n"
                      "        x: [1, 2]\n        include: [{x: 3}]\n    steps: [{run: echo}]\n")
        check("r2#20 standalone include legs are charged", q.workflow_slots(d, "linux") == 3, str(q.workflow_slots(d, "linux")))
        d = wf("wfl", "on: push\nconcurrency: {group: amd-ci-gfx1151-gpu, cancel-in-progress: false}\njobs:\n"
                      "  a:\n    runs-on: [self-hosted, Linux, strix-halo, devlab-dispatch]\n    steps: [{run: echo}]\n")
        check("r2#10 a workflow-level GPU group is exclusive", q.workflow_traits(d) == ("exclusive", "linux")
              and ("amd-ci-gfx1151-gpu", "workflow") in q.group_scopes(d))
        d = wf("mx", "on: push\njobs:\n  a:\n    runs-on: [self-hosted, Linux]\n    strategy: {matrix: {x: [1, 2]}}\n"
                     "    concurrency: {group: amd-ci-gfx1151-gpu}\n    steps: [{run: echo}]\n")
        try:
            q.group_jobs(d)
            refused = False
        except SystemExit:
            refused = True
        check("r2#18 a grouped matrix is refused at admission", refused)
        src = td / "src"
        (src / "sub").mkdir(parents = True)
        (src / "a.txt").write_text("x", encoding = "utf-8")
        os.symlink(src / "sub", src / "link")
        try:
            q.tree_digest(src)
            ok = False
        except ValueError:
            ok = True
        check("r2#12 a directory symlink is not silently dropped from the digest", ok)

    t = {"id": "c", "mode": "exclusive", "state": "pushed", "os": "linux", "created": 0, "gpu_jobs": ["GPU", "GPU"]}
    q.apply_run(t, {"databaseId": 1, "status": "in_progress"}, None, [{"name": "GPU", "status": "in_progress"}])
    check("r2#11 one returned job does not satisfy two declarations", t["state"] == "pushed", str(t))
    t = {"id": "c", "mode": "exclusive", "state": "pushed", "os": "linux", "created": 0, "gpu_jobs": ["GPU", "GPU (stage 2)"]}
    q.apply_run(t, {"databaseId": 1, "status": "in_progress"}, None, [{"name": "GPU (stage 2)", "status": "in_progress"}])
    check("r2#19 a literal name is not a matrix prefix", t["state"] == "pushed", str(t))
    w = {"id": "w", "mode": "exclusive", "state": "pushed", "os": "linux", "created": 0, "group_scope": "workflow"}
    q.apply_run(w, {"databaseId": 1, "status": "in_progress"}, None, [{"name": "a", "status": "in_progress"}])
    check("r2#10 a workflow-level ticket runs once its run does", w["state"] == "running", str(w))
    pq = (ROOT / "push_queue.py").read_text(encoding = "utf-8")
    check("r2#24 the cancelled retry goes through the declared names, not the GPU-word fallback",
          "if exclusive and cancelled and not jobs:" in pq and "if cancelled and not exclusive" in pq)

    # 23: the pack is on disk before the push
    saved = []
    T = [{"id": "a", "mode": "exclusive", "state": "waiting", "os": "linux", "created": 1, "pack_key": "k", "user": "u",
          "branch": "a"},
         {"id": "b", "mode": "exclusive", "state": "waiting", "os": "linux", "created": 2, "pack_key": "k", "user": "u",
          "branch": "b"}]

    def crash_push(tk):
        raise KeyboardInterrupt
    try:
        q.dispatch(T, push_fn = crash_push, persist = lambda ts: saved.append(json.loads(json.dumps(ts))),
                   pack_fn = lambda ms: {"id": "pk", "dir": "/x", "branch": "p", "mode": "exclusive", "os": "linux",
                                         "state": "waiting", "created": 1, "user": "u", "members": ["a", "b"]})
    except KeyboardInterrupt:
        pass
    snap = {t["id"]: t["state"] for t in (saved[-1] if saved else [])}
    check("r2#23 an interrupted pack push leaves a tracked reservation on disk",
          snap.get("pk") == "pushed" and snap.get("a") == snap.get("b") == "packed", str(snap))
    T2 = [{"id": "m", "state": "packed", "pack_id": "pk", "pack_key": "k"},
          {"id": "pk", "state": "done", "conclusion": "no_run"}]
    q.sync_packed(T2)
    check("r2#23 a pack that never produced a run releases its members", T2[0]["state"] == "waiting")

    # P2s
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        r = _scaffold(["--batch", str(td / "b.json"), "--probe", "bf16", "--no-suites", "--out", str(td / "o"), "--branch", "b"]) \
            if (td / "b.json").write_text(json.dumps([{"pr": 1, "label": "-x"}, {"pr": 2}]), encoding = "utf-8") else None
        text = (td / "o" / ".github" / "workflows" / "b.yml").read_text(encoding = "utf-8") if r and r.returncode == 0 else ""
        check("r2#25 label pairs follow `--`", "--kind gpu \\\n            -- -x=1 t2=2" in text, (r.stdout + r.stderr)[-200:] if r else "")
        for lab in ("-x", "t2"):
            (td / "out" / lab / "gpu").mkdir(parents = True)
            (td / "out" / lab / "gpu" / "verdict.json").write_text(json.dumps({"verdict": "NO_REGRESSION"}), encoding = "utf-8")
        env = {k: v for k, v in os.environ.items() if k != "GITHUB_STEP_SUMMARY"}
        r = subprocess.run([sys.executable, str(ROOT / "lib" / "batch_summary.py"), "--out-root", str(td / "out"), "--",
                            "-x=1", "t2=2"], capture_output = True, text = True, env = env)
        check("r2#25 batch_summary reads a leading-hyphen label", r.returncode == 0, (r.stdout + r.stderr)[-200:])
        out = td / "sc.json"
        (td / "sc_obs.json").write_text(json.dumps({"hip": "7", "gpu_available": True, "arch": "gfx1151"}), encoding = "utf-8")
        fake = td / "fakepy.py"
        fake.write_text("import sys\nsys.exit(17)\n", encoding = "utf-8")
        r = subprocess.run([sys.executable, str(ROOT / "lib" / "amd_setup_check.py"), "--python", sys.executable,
                            "--checkout", str(td), "--out", str(out), "--unsloth", "skip"],
                           capture_output = True, text = True, env = dict(os.environ, CUDA_VISIBLE_DEVICES = ""))
        check("r2#26 a stale observation never passes the setup check", r.returncode == 1 and not (td / "sc_obs.json").read_text(
            encoding = "utf-8").startswith('{"hip": "7"'), r.stdout[-200:])
    r = subprocess.run([sys.executable, str(ROOT / "lib" / "gate.py"), "--host-only", "--min-gpus", "2"],
                       capture_output = True, text = True)
    check("r2#27 --host-only refuses torch-derived requirements", r.returncode == 2, r.stderr[-200:])
    sc = (ROOT / "scaffold.py").read_text(encoding = "utf-8")
    check("r2#28 the unused helper is gone", "_add_step_keys" not in sc)
    r = _scaffold(["--pr", "5", "--windows", "--windows-rocm-torch", "torch==2.11.0+rocm7.14.0", "--out",
                   str(Path(tempfile.mkdtemp()) / "w"), "--branch", "w"])
    hcs = (ROOT / "lib" / "host_cache.py").read_text(encoding = "utf-8")
    check("r2#14 Windows ROCm torch: first pass from AMD's index only, --no-deps (host_cache.build), pinned second pass",
          '"--no-deps", "--index-url", index' in hcs and "PIP_CONFIG_FILE" in hcs and '"-c", str(pins)' in hcs
          and "--index https://repo.amd.com/rocm/whl-multi-arch/" in sc and "torch_pins.txt" in sc and r.returncode == 0)


def test_audit_hook_survives_os_exit_and_chains_once() -> None:
    print("\naudit hook: os._exit and forked workers leave evidence; no recursive sitecustomize chain")
    diff = _load(ROOT / "lib" / "differential.py")
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        for name in ("base", "head"):
            (td / name / "mypkg").mkdir(parents = True)
            (td / name / "mypkg" / "__init__.py").write_text(f"WHO = {name!r}\n", encoding = "utf-8")
        probe = td / "probe.py"
        probe.write_text("import argparse, json, os, sys\nap = argparse.ArgumentParser()\n"
                         "ap.add_argument('--state'); ap.add_argument('--checkout'); ap.add_argument('--out')\n"
                         "a = ap.parse_args()\n"
                         f"sys.path.insert(0, {str(td / 'head')!r})\n"
                         "pid = os.fork()\n"
                         "if pid == 0:\n    import mypkg\n    os._exit(0)\n"
                         "os.waitpid(pid, 0)\nopen(a.out, 'w').write('{}')\nos._exit(0)\n", encoding = "utf-8")
        out = td / "out"
        out.mkdir()
        cks = {"base": str(td / "base"), "head": str(td / "head")}
        o = diff.run_probe(probe, "base", cks["base"], out, sys.executable, [], ["mypkg"], cks)
        check("r2#8 a forked worker that imports the head and leaves by os._exit is caught",
              o.get("_wrong_tree") == ["mypkg"], str(o))
        # r2#22: our hook ahead of a nvidia-style hook that scans from the front must load each once
        other = td / "other"
        other.mkdir()
        (other / "sitecustomize.py").write_text(
            "import os, sys, importlib.util\nsys._n = getattr(sys, '_n', 0) + 1\n"
            "here = os.path.dirname(os.path.abspath(__file__))\npassed = False\n"
            "for e in sys.path:\n    if os.path.abspath(e or '.') == here:\n        passed = True; continue\n"
            "    if not passed: continue\n    c = os.path.join(e or '.', 'sitecustomize.py')\n"
            "    if os.path.isfile(c):\n        s = importlib.util.spec_from_file_location('x', c)\n"
            "        m = importlib.util.module_from_spec(s); s.loader.exec_module(m); break\n", encoding = "utf-8")
        env = dict(os.environ, PYTHONPATH = os.pathsep.join([str(diff.AUDIT_SITE), str(other)]))
        r = subprocess.run([sys.executable, "-c", "import sys; print(getattr(sys, '_n', 0))"], capture_output = True,
                           text = True, env = env)
        check("r2#22 the shadowed hook runs exactly once", r.stdout.strip() == "1", r.stdout + r.stderr[-200:])
    nv = (ROOT / "lib" / "nvidia_identity.py").read_text(encoding = "utf-8")
    check("r2#22 nvidia_identity chains forward only", "if not passed:" in nv)
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        (td / "c" / "mypkg").mkdir(parents = True)
        (td / "c" / "mypkg" / "__init__.py").write_text("", encoding = "utf-8")
        probe = td / "p.py"
        probe.write_text("import argparse, json, subprocess, sys\nap = argparse.ArgumentParser()\n"
                         "ap.add_argument('--state'); ap.add_argument('--checkout'); ap.add_argument('--out')\n"
                         "ap.add_argument('--inner', action='store_true')\na = ap.parse_args()\n"
                         "if not a.inner:\n    sys.exit(subprocess.run([sys.executable, '-S', __file__, '--inner', '--state', "
                         "a.state, '--checkout', a.checkout, '--out', a.out]).returncode)\n"
                         "import site; site.main(); import mypkg\nopen(a.out, 'w').write('{}')\n", encoding = "utf-8")
        (td / "o").mkdir()
        o = diff.run_probe(probe, "base", str(td / "c"), td / "o", sys.executable, [], ["mypkg"], {"base": str(td / "c")})
        check("live#1 a launcher whose child runs the probe script (Windows venv python.exe) counts as the probe",
              not o.get("_origin_check_failed") and not o.get("_wrong_tree"), str(o))


def test_review_1118_final() -> None:
    print("\nreview 1118 final: fresh evidence only, per-command E110, exact GPU names, per-OS slots, step budgets")
    import yaml
    import differential as D
    import lint_workflow as L
    q = _load(ROOT / "push_queue.py")
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        # #1: a reused out-dir never pairs an old obs_<state>.json with this run.
        out = td / "out"
        out.mkdir()
        (out / "obs_base.json").write_text(json.dumps({"stale": True}), encoding = "utf-8")
        probe = td / "silent.py"
        probe.write_text("import sys\nsys.exit(1)\n", encoding = "utf-8")
        ck = td / "ck"
        ck.mkdir()
        o = D.run_probe(probe, "base", str(ck), out, sys.executable, [], watched = [])
        check("#1 a probe that writes nothing reads _missing_output, not the old file",
              o.get("_missing_output") is True and "stale" not in o, str(o))
        # #5 / #17: old verdict removed; criteria callbacks never see a missing observation.
        (out / "verdict.json").write_text(json.dumps({"verdict": "NO_REGRESSION"}), encoding = "utf-8")
        (out / "VERDICT.md").write_text("old\n", encoding = "utf-8")
        crit = td / "crit.py"
        crit.write_text("MODE = 'regression'\nNEEDS = []\n"
                        "def gates(o):\n    raise RuntimeError('gates saw a missing observation')\n"
                        "def table(o):\n    raise RuntimeError('table saw a missing observation')\n"
                        "def head_is_worse(b, h):\n    return False, ''\n", encoding = "utf-8")
        states = td / "states.json"
        states.write_text(json.dumps({"paths": {"base": str(ck), "head": str(ck)}, "commits": {}}), encoding = "utf-8")
        r = subprocess.run([sys.executable, str(ROOT / "lib" / "differential.py"), "--states", str(states), "--probe",
                            str(probe), "--criteria", str(crit), "--out-dir", str(out)], capture_output = True, text = True)
        v = json.loads((out / "verdict.json").read_text(encoding = "utf-8")) if (out / "verdict.json").is_file() else {}
        check("#5/#17 missing observations are INCONCLUSIVE before any criteria callback runs",
              r.returncode == 0 and v.get("verdict") == "INCONCLUSIVE" and "no fresh observation" in v.get("why", ""),
              (r.stdout + r.stderr)[-400:] + str(v))
        dsrc = (ROOT / "lib" / "differential.py").read_text(encoding = "utf-8")
        check("#5 the previous verdict files are removed before the run starts",
              'for stale in ("verdict.json", "VERDICT.md", "observations.json")' in dsrc
              and dsrc.index("for stale in") < dsrc.index("start_fixture(\n"))

        # #4: an import of another tree stays in the record after the right one is restored.
        a, b = td / "A", td / "B"
        for root in (a, b):
            (root / "pkgx").mkdir(parents = True)
            (root / "pkgx" / "__init__.py").write_text("", encoding = "utf-8")
        audit = td / "audit"
        env = D.state_env(str(a), ["pkgx"], audit)
        code = ("import sys, importlib\nimport pkgx\nsys.path.insert(0, %r)\ndel sys.modules['pkgx']\nimport pkgx\n"
                "sys.path.remove(%r)\ndel sys.modules['pkgx']\nimportlib.invalidate_caches()\nimport pkgx\n") % (str(b), str(b))
        script = td / "swap.py"
        script.write_text(code, encoding = "utf-8")
        subprocess.run([sys.executable, str(script)], env = env, capture_output = True, cwd = str(td))
        recs = D.read_audit(audit) or []
        got = D.judge_origins(recs, ["pkgx"], str(a), "base", {"base": str(a), "head": str(b)})
        check("#4 an import of the other tree is kept after the own tree is restored",
              got.get("_wrong_tree") == ["pkgx"] and len(got["_import_origins"]["pkgx"]) == 2, str(got))
        check("#4 a legacy string origin still reads",
              D.judge_origins([{"origins": {"pkgx": str(a / "pkgx" / "__init__.py")}}], ["pkgx"], str(a), "base",
                              {"base": str(a)}).get("_wrong_tree") is None)

    # #6: a probe that wrote JSON and then failed is no evidence.
    bf = _load(ROOT / "criteria" / "bf16_no_regression.py")
    good = {"_probe_rc": 3, "hip": "6.4", "gpu_available": True, "arch": "gfx1151"}
    check("#6 a nonzero _probe_rc is an environment problem", bf.environment_problems(good) == ["bf16 probe exited 3"],
          str(bf.environment_problems(good)))
    check("#6 rc 0 is not", bf.environment_problems({**good, "_probe_rc": 0}) == [])

    # #2: the Windows template tears down; the diffusion route renders exactly one teardown.
    wt = (ROOT / "templates" / "workflow_windows.yml").read_text(encoding = "utf-8")
    steps = (yaml.safe_load(wt)["jobs"]["windows"]["steps"])
    stop = [i for i, st in enumerate(steps) if "-CurrentJobOnly" in str(st.get("run") or "")]
    up = [i for i, st in enumerate(steps) if str(st.get("uses", "")).startswith("actions/upload-artifact")]
    check("#2 the Windows job runs the always() teardown before the upload",
          len(stop) == 1 and steps[stop[0]].get("if") == "always()" and up and stop[0] < up[0], f"{stop} {up}")
    sys.path.insert(0, str(ROOT.parent / "diffusion_bench" / "amd"))
    try:
        GW = _load(ROOT.parent / "diffusion_bench" / "amd" / "gen_workflow.py")
        hw = GW.harden_windows(wt)
        check("#2 diffusion's Windows workflow renders one teardown, not two",
              hw.count('windows_preclean.ps1" -CurrentJobOnly') == 1, str(hw.count("-CurrentJobOnly")))
        h = GW.JOB
        check("#25 Linux diffusion plans run the base-arm bf16 setup check before measuring",
              "amd_setup_check.py" in h and '--checkout "$AMD_CI_WORK/states/base"' in h
              and h.index("amd_setup_check.py") < h.index("Differential ({title})")
              and h.index("Environment and real gate") < h.index("amd_setup_check.py"))
    finally:
        sys.path.remove(str(ROOT.parent / "diffusion_bench" / "amd"))

    # #10: the startup preclean never trusts an AMD_CI_WORK outside RUNNER_TEMP.
    ps = (ROOT / "lib" / "windows_preclean.ps1").read_text(encoding = "utf-8")
    check("#10 startup roots: RUNNER_TEMP, plus AMD_CI_WORK only inside it",
          "$roots = @($env:AMD_CI_WORK, $env:RUNNER_TEMP)" not in ps and "ignoring it" in ps)
    import shutil
    if shutil.which("pwsh"):
        with tempfile.TemporaryDirectory() as td:
            rt, other = Path(td) / "rt", Path(td) / "elsewhere"
            rt.mkdir()
            other.mkdir()
            # Linux paths never carry the `\` boundary, so nothing can match and nothing is stopped here.
            r = subprocess.run(["pwsh", "-NoProfile", "-File", str(ROOT / "lib" / "windows_preclean.ps1")],
                               capture_output = True, text = True, timeout = 120,
                               env = {**os.environ, "RUNNER_TEMP": str(rt), "AMD_CI_WORK": str(other)})
            check("#10 an outside AMD_CI_WORK is ignored at startup", "not inside RUNNER_TEMP; ignoring it" in r.stdout
                  and "orphans stopped: 0" in r.stdout, (r.stdout + r.stderr)[-300:])

    # #3 / #7 / #18: E110 per command, per installer, continuation lines joined.
    def e110(run: str, env: dict | None = None) -> list:
        doc = {"jobs": {"j": {"env": env or {}, "steps": [{"run": "pip install torch==2.9"}, {"name": "s", "run": run}]}}}
        return [f for f in L.lint_setup(doc) if f[0] == "E110"]
    check("#3 one install's -c does not exempt the next", len(e110("pip install -c c.txt a && pip install b")) == 1,
          str(e110("pip install -c c.txt a && pip install b")))
    check("#3 ... nor its --no-deps across `;` or a pipe",
          len(e110("pip install --no-deps a; pip install b | tee log")) == 1)
    check("#18 an option on a continuation line stays with its install", e110("pip install foo \\\n  --no-deps") == [],
          str(e110("pip install foo \\\n  --no-deps")))
    check("#18 PowerShell backtick continuation too", e110("pip install foo `\n  -c c.txt") == [])
    check("#7 PIP_CONSTRAINT does not cover uv pip", len(e110("uv pip install a", {"PIP_CONSTRAINT": "c"})) == 1)
    check("#7 UV_CONSTRAINT does not cover pip", len(e110("pip install a", {"UV_CONSTRAINT": "c"})) == 1)
    check("#7 the matching key does", e110("uv pip install a", {"UV_CONSTRAINT": "c"}) == []
          and e110("pip install a", {"PIP_CONSTRAINT": "c"}) == [])
    check("#7 an export of both covers both", e110("export PIP_CONSTRAINT=c UV_CONSTRAINT=c\nuv pip install a\npip install b") == [])
    check("#3 a quoted `;` or a `# pip install` comment is not a command", e110('echo "x; pip install y"  # pip install z') == [])

    # #19 / #30: E111 on independent jobs in one group; a matrix whose legs render distinct groups is fine.
    def e111(jobs: dict) -> list:
        return [f for f in L.lint_setup({"jobs": jobs}) if f[0] == "E111"]
    g = {"group": "amd-ci-gfx1151-gpu"}
    check("#19 two independent jobs in one reserved group are E111",
          len(e111({"a": {"concurrency": g, "steps": []}, "b": {"concurrency": g, "steps": []}})) == 1)
    check("#19 a needs chain is not", e111({"a": {"concurrency": g, "steps": []},
                                            "b": {"concurrency": g, "needs": "a", "steps": []}}) == [])
    check("#30 a single-axis matrix with a per-leg group is not E111",
          e111({"m": {"strategy": {"matrix": {"leg": [1, 2, 3]}}, "concurrency": {"group": "amd-${{ matrix.leg }}"},
                      "steps": []}}) == [])
    check("#30 a fixed group on a matrix still is",
          len(e111({"m": {"strategy": {"matrix": {"leg": [1, 2]}}, "concurrency": g, "steps": []}})) == 1)
    check("#30 a per-leg group with include stays E111 (legs not provably distinct)",
          len(e111({"m": {"strategy": {"matrix": {"leg": [1, 2], "include": [{"leg": 1, "x": 1}]}},
                          "concurrency": {"group": "amd-${{ matrix.leg }}"}, "steps": []}})) == 1)

    # #11 / #20 / #23: admission demands unique literal GPU names, ordered by needs.
    def admit(jobs: dict):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / ".github" / "workflows").mkdir(parents = True)
            (d / ".github" / "workflows" / "x.yml").write_text(yaml.safe_dump({"on": "push", "jobs": jobs}), encoding = "utf-8")
            try:
                return q.group_jobs(d)
            except SystemExit as e:
                return f"refused: {e}"
    gg = {"group": "amd-ci-gfx1151-gpu"}
    check("#11 a templated GPU job name is refused", str(admit({"g": {"name": "GPU ${{ vars.PHASE }}", "concurrency": gg}})).startswith("refused"))
    check("#11 an ungrouped job that can render as the GPU name is refused",
          str(admit({"g": {"name": "GPU measure", "concurrency": gg}, "d": {"name": "GPU ${{ vars.X }}"}})).startswith("refused"))
    check("#20 two GPU jobs with no needs order are refused",
          str(admit({"a": {"name": "A", "concurrency": gg}, "b": {"name": "B", "concurrency": gg}})).startswith("refused"))
    check("#20 a needs chain is admitted",
          admit({"a": {"name": "A", "concurrency": gg}, "b": {"name": "B", "concurrency": gg, "needs": ["a"]}}) == ["A", "B"])
    t = {"id": "e", "mode": "exclusive", "gpu_jobs": ["GPU measure"]}
    sel = q._ticket_gpu_jobs(t, [{"name": "GPU measure"}, {"name": "GPU bookkeeping"}])
    check("#23 the run's jobs are matched by the exact admitted name", [j["name"] for j in sel] == ["GPU measure"], str(sel))
    # #29: legacy templated names: one-to-one whatever the listing order.
    legacy = {"gpu_jobs": ["GPU ${{ x }}", "GPU a"]}
    jobs_ = [{"name": "GPU a", "status": "in_progress"}, {"name": "GPU b", "status": "in_progress"}]
    check("#29 a broad pattern gives up the row a narrower one needs", q._all_gpu_jobs_started(legacy, jobs_))

    # #8: the refused pack is finished in the persisted snapshot too.
    snaps = []
    T = [{"id": "a", "mode": "exclusive", "state": "waiting", "os": "linux", "created": 1, "pack_key": "k", "user": "u",
          "branch": "a", "remote": "r"},
         {"id": "b", "mode": "exclusive", "state": "waiting", "os": "linux", "created": 2, "pack_key": "k", "user": "u",
          "branch": "b", "remote": "r"}]
    q.dispatch(T, push_fn = lambda tk: tk["id"] != "pk",
               pack_fn = lambda ms: {"id": "pk", "dir": "/x", "branch": "p", "mode": "exclusive", "os": "linux",
                                     "state": "waiting", "created": 1, "user": "u"},
               persist = lambda ts: snaps.append(json.loads(json.dumps(ts))))
    last = {x["id"]: x for x in snaps[-1]} if snaps else {}
    check("#8 the last persisted snapshot has the pack finished, its members waiting",
          last.get("pk", {}).get("state") == "done" and not last["pk"].get("provisional")
          and all(last[m]["state"] == "waiting" for m in ("a", "b")), str(last))

    # #12: --no-wait only after a confirmed push.
    check("#12 a member of a provisional pack is not done waiting",
          not q.no_wait_done({"state": "packed"}, {"state": "pushed", "provisional": True}))
    check("#12 a member of a confirmed pack is", q.no_wait_done({"state": "packed"}, {"state": "pushed"}))
    check("#12 a provisional own push is not", not q.no_wait_done({"state": "pushed", "provisional": True}, None))

    # #13 / #14 / #27: per-OS charges, a zero cap admits nothing.
    win = {"id": "w", "mode": "shared", "state": "waiting", "os": "windows", "created": 1, "control_jobs": 0,
           "slots_by_os": {"windows": 2, "linux": 1}}
    busy = [{"id": f"l{i}", "mode": "shared", "state": "running", "os": "linux", "created": 0} for i in range(2)]
    check("#14 a Windows branch is not admitted while its own Linux job has no slot",
          q.plan(busy + [win], {"linux": 2, "windows": 14}) == [], str(q.plan(busy + [win], {"linux": 2, "windows": 14})))
    check("#14 it is once there is one", q.plan(busy[:1] + [win], {"linux": 2, "windows": 14}) == ["w"])
    check("#27 a zero cap admits nothing", q.plan([{"id": "s", "mode": "shared", "state": "waiting", "os": "linux",
                                                    "created": 0}], {"linux": 0, "windows": 0}) == [])
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        (d / ".github" / "workflows").mkdir(parents = True)
        (d / ".github" / "workflows" / "x.yml").write_text(yaml.safe_dump({"jobs": {
            "w": {"runs-on": ["self-hosted", "Windows"]}, "w2": {"runs-on": ["self-hosted", "Windows"]},
            "c": {"runs-on": ["self-hosted", "Linux"]}}}), encoding = "utf-8")
        check("#13 the ticket records every OS it uses", q.slots_by_os(d, "windows") == {"linux": 1, "windows": 2},
              str(q.slots_by_os(d, "windows")))

    # #24: a cancelled run with an incomplete listing is held, then finished.
    t = {"id": "c", "mode": "exclusive", "state": "pushed", "os": "linux", "created": 0, "gpu_jobs": ["GPU"]}
    q.apply_run(t, {"databaseId": 1, "status": "completed", "conclusion": "cancelled"}, None, [{"name": "suites"}])
    check("#24 a cancelled run whose GPU job is not listed yet keeps the ticket", t["state"] == "pushed", str(t))
    t["cancel_seen_at"] = time.time() - q.CANCEL_GRACE_S - 1
    q.apply_run(t, {"databaseId": 1, "status": "completed", "conclusion": "cancelled"}, None, [{"name": "suites"}])
    check("#24 after the grace it is finished", t["state"] == "done" and t["conclusion"] == "cancelled", str(t))

    # #28: each member is judged on its own targets.
    pack = {"id": "pk", "members": ["m1", "m2"], "state": "done", "conclusion": "failure"}
    jobs_ = [{"name": "GPU measurement (exclusive), batch of 2, q1 PR 1, q2 PR 2", "steps": [
        {"name": "Differential (q1, PR 1)", "conclusion": "success"},
        {"name": "Differential (q2, PR 2)", "conclusion": "failure"}]},
        {"name": "[q1] PR 1 suites, base vs head", "conclusion": "success"}]
    pack["member_conclusions"] = q.member_conclusions(pack, jobs_)
    T = [pack, {"id": "m1", "state": "packed", "pack_id": "pk"}, {"id": "m2", "state": "packed", "pack_id": "pk"}]
    q.sync_packed(T)
    check("#28 a member is not failed by its sibling", T[1]["conclusion"] == "success" and T[2]["conclusion"] == "failure"
          and T[1]["pack_conclusion"] == "failure", str(T))

    # #26: the pack's scaffold input (local absolute paths) never lands in the committed dir.
    pq = (ROOT / "push_queue.py").read_text(encoding = "utf-8")
    check("#26 pack_targets.json is written outside the staged dir", '(out / "pack_targets.json")' not in pq
          and "TemporaryDirectory(dir = out.parent)" in pq)

    # #21 / #22: the staged workflow must be the admitted one; an unknown push outcome asks the remote.
    with _GitIdentity(), tempfile.TemporaryDirectory() as td:
        td = Path(td)
        remote = td / "r.git"
        subprocess.run(["git", "init", "-q", "--bare", str(remote)], check = True)
        d = td / "w"
        _ci_dir(d)
        r21 = td / "r21.git"   # its own remote: #22 below pushes another repo's history to `b` of `remote`
        subprocess.run(["git", "init", "-q", "--bare", str(r21)], check = True)
        tk = {"id": "x", "dir": str(d), "branch": "b", "remote": str(r21), "mode": "shared", "os": "linux",
              "state": "waiting", "workflow_digest": q.dir_workflow_digest(d)}
        (d / ".github" / "workflows" / "b.yml").write_text(
            "on: push\njobs:\n  gpu:\n    strategy: {matrix: {a: [1, 2, 3]}}\n    steps:\n      - run: python3 amd_ci/probes/p.py\n",
            encoding = "utf-8")
        ok = q.push(tk)
        check("#21 (scan 1211 #4) a workflow edited after admission is re-admitted in place and pushed when its lane "
              "is unchanged", ok is True and tk["state"] == "pushed" and tk.get("readmitted") == 1
              and tk["workflow_digest"] == q.dir_workflow_digest(d) and "matrix" in _remote_files(r21)[".github/workflows/b.yml"],
              str(tk))
        d2 = td / "w2"
        _ci_dir(d2)
        # The real remote_ref (unpatched): the ref check must answer, not always read "unreadable".
        t1 = {"id": "v", "dir": str(d2), "branch": "b", "remote": str(remote), "mode": "shared", "os": "linux",
              "state": "waiting"}
        q.push(t1)
        h1 = subprocess.run(["git", "-C", str(d2), "rev-parse", "HEAD"], capture_output = True, text = True).stdout.strip()
        check("#22 remote_ref reads a landed ref, a missing ref and an unreadable remote apart",
              q.remote_ref(d2, str(remote), "refs/heads/b") == h1 and q.remote_ref(d2, str(remote), "refs/heads/no") == ""
              and q.remote_ref(d2, str(td / "missing.git"), "refs/heads/b") is None,
              f"{q.remote_ref(d2, str(remote), 'refs/heads/b')} {h1}")
        saved = (q.PUSH_TIMEOUT_S, q.remote_ref)
        try:
            q.PUSH_TIMEOUT_S = 0.0001
            q.remote_ref = lambda *a: None
            t2 = {"id": "y", "dir": str(d2), "branch": "b", "remote": str(remote), "mode": "shared", "os": "linux",
                  "state": "waiting"}
            ok = q.push(t2)
            check("#22 a timed-out push with an unreadable remote stays reserved as pushed",
                  ok is True and t2["state"] == "pushed" and t2.get("provisional") is True, str(t2))
            q.PUSH_TIMEOUT_S = 300
            t3 = {"id": "z", "dir": str(d2), "branch": "b", "remote": str(td / "missing.git"), "mode": "shared",
                  "os": "linux", "state": "waiting"}
            head = subprocess.run(["git", "-C", str(d2), "rev-parse", "HEAD"], capture_output = True, text = True).stdout.strip()
            q.remote_ref = lambda *a: None
            ok = q.push(t3)
            check("#22 a definitive refusal is a failure", ok is False and t3.get("push_failures") == 1, str(t3))
            q.remote_ref = lambda *a: subprocess.run(["git", "-C", str(d2), "rev-parse", "HEAD"], capture_output = True,
                                                     text = True).stdout.strip()
            t4 = dict(t3, push_failures = 0)
            ok = q.push(t4)
            check("#22 a reported failure whose ref landed is counted as pushed",
                  ok is True and t4["state"] == "pushed" and not t4.get("provisional"), f"{t4} {head}")
        finally:
            q.PUSH_TIMEOUT_S, q.remote_ref = saved

    # #15 / #16: a serial batch gives each target's Resolve and Differential their own step timeout.
    with tempfile.TemporaryDirectory() as td:
        r = _scaffold(["--pr", "11,12,13", "--out", str(Path(td) / "b"), "--branch", "bb"])
        wf = Path(td) / "b" / ".github" / "workflows" / "bb.yml"
        doc = yaml.safe_load(wf.read_text(encoding = "utf-8")) if wf.is_file() else {}
        job = (doc.get("jobs") or {}).get("gpu_batch") or {}
        st = {s.get("name"): s for s in job.get("steps") or []}
        res = [s for n, s in st.items() if str(n).startswith("Resolve states (")]
        dif = [s for n, s in st.items() if str(n).startswith("Differential (")]
        check("#15/#16 every Resolve and Differential step of the batch has a timeout",
              r.returncode == 0 and len(res) == 3 and len(dif) == 3
              and all(isinstance(s.get("timeout-minutes"), int) for s in res + dif),
              (r.stdout + r.stderr)[-300:] + str([(s.get("name"), s.get("timeout-minutes")) for s in res + dif]))
        if res and dif:
            total = 75 + 2 + 3 * (res[0]["timeout-minutes"] + dif[0]["timeout-minutes"])
            check("#15/#16 the job budget covers setup, every target and the summary, within 6 h",
                  job.get("timeout-minutes") == min(360, total) <= 360, f"{job.get('timeout-minutes')} vs {total}")

    # #9: the Windows diffusion runtime pins the provisioned ROCm torch before any top-up.
    sys.path.insert(0, str(ROOT.parent / "diffusion_bench" / "amd"))
    sys.path.insert(0, str(ROOT.parent / "diffusion_bench"))
    try:
        dp = _load(ROOT.parent / "diffusion_bench" / "amd" / "diffusion_probe.py")
        calls = []

        class FakeSub:
            @staticmethod
            def run(cmd, **kw):
                Path(cmd[cmd.index("--out") + 1]).write_text("torch==2.9.0+rocm\n", encoding = "utf-8")
                return subprocess.CompletedProcess(cmd, 0, "", "")
        saved = (dp.pip, dp.subprocess, dp.platform.system, dp.patch_state)
        try:
            dp.patch_state = lambda checkout: "OK"
            dp.pip = lambda args, log, timeout = 3600: calls.append(list(args)) or 0
            dp.subprocess = FakeSub
            dp.platform.system = lambda: "Windows"
            with tempfile.TemporaryDirectory() as td:
                out = dp.ensure_runtime("auto", {"vendor": "amd", "hip": None, "packages": {}}, Path(td), Path(td))
            after = calls[1:]
            check("#9 every top-up after the ROCm torch install is constrained (-c)",
                  calls and "--index-url" in calls[0] and after and all(c[:1] == ["-c"] for c in after)
                  and out.get("constraints"), str(calls))
            check("the Windows runtime installs unsloth from the checkout and unsloth-zoo, both without their dependencies",
                  any(c[-2] == "--no-deps" and c[-1] == td for c in after)
                  and any(c[-2] == "--no-deps" and c[-1] == dp.ZOO_SPEC for c in after), str(calls))
            dp.patch_state = lambda checkout: "MISSING: no unsloth_zoo"
            why = ""
            try:
                dp.ensure_runtime("auto", {"vendor": "amd", "hip": None, "packages": {}}, Path(td), Path(tempfile.gettempdir()))
            except RuntimeError as exc:
                why = str(exc)
            check("a Studio that cannot apply its unsloth_zoo patches stops the run as VOID", why.startswith("VOID"), why)
            dp.patch_state = lambda checkout: "OK"
            dp.pip = lambda args, log, timeout = 3600: 1
            try:
                dp.ensure_runtime("auto", {"vendor": "amd", "hip": None, "packages": {}}, Path("."), Path("."))
                raised = False
            except RuntimeError:
                raised = True
            check("#9 a failed ROCm torch install stops the run", raised)
        finally:
            dp.pip, dp.subprocess, dp.platform.system, dp.patch_state = saved
    finally:
        sys.path.remove(str(ROOT.parent / "diffusion_bench" / "amd"))
        sys.path.remove(str(ROOT.parent / "diffusion_bench"))


def test_transcript_fixes_1205() -> None:
    print("\n2026-12-05 transcript fixes: unchanged resubmit with a workflow digest, unopenable tick.lock, scaffold refusal text")
    q = _load(ROOT / "push_queue.py")
    with _GitIdentity(), tempfile.TemporaryDirectory() as td:
        remote = Path(td) / "remote.git"
        subprocess.run(["git", "init", "-q", "--bare", str(remote)], check = True)
        d = Path(td) / "ci"
        _ci_dir(d)
        digest = q.dir_workflow_digest(d)

        def tip():
            return subprocess.run(["git", "--git-dir", str(remote), "rev-parse", "refs/heads/b"],
                                  capture_output = True, text = True).stdout.strip()
        t1 = {"id": "a", "dir": str(d), "branch": "b", "remote": str(remote), "mode": "shared", "os": "linux",
              "workflow_digest": digest}
        check("a first push with a workflow digest succeeds", q.push(t1) is True, str(t1))
        first = tip()
        # the 2026-12-04 failure: an unchanged dir re-submitted with its digest made a plain commit with
        # nothing staged ("nothing to commit") because the digest dict was stored in `staged`
        t2 = {"id": "b", "dir": str(d), "branch": "b", "remote": str(remote), "mode": "shared", "os": "linux",
              "workflow_digest": digest}
        ok = q.push(t2)
        second = tip()
        check("an unchanged resubmit with its digest pushes a new commit instead of failing",
              ok is True and first and second and first != second, f"{ok} {t2.get('error', '')} {first} -> {second}")
    with tempfile.TemporaryDirectory() as td:
        old = os.environ.get("AMD_CI_QUEUE_DIR")
        os.environ["AMD_CI_QUEUE_DIR"] = td
        real = q._open_lock

        def deny(path):
            raise PermissionError(13, "Permission denied", str(path))
        q._open_lock = deny
        import contextlib as _cl
        import io as _io
        err = _io.StringIO()
        try:
            with _cl.redirect_stderr(err), q.tick_lock() as mine:
                pass
            check("a tick.lock that cannot be opened skips the tick instead of crashing", mine is False, str(mine))
            check("and says the ticket stays queued and not to push around the queue",
                  "stays queued" in err.getvalue() and "do not push the branch around the queue" in err.getvalue(),
                  err.getvalue())
        finally:
            q._open_lock = real
            if old is None:
                os.environ.pop("AMD_CI_QUEUE_DIR", None)
            else:
                os.environ["AMD_CI_QUEUE_DIR"] = old
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "ci prior"
        (out / ".github" / "workflows").mkdir(parents = True)
        (out / ".github" / "workflows" / "old.yml").write_text("on: push\n", encoding = "utf-8")
        r = subprocess.run([sys.executable, str(ROOT / "scaffold.py"), "--pr", "1", "--out", str(out)],
                           capture_output = True, text = True)
        msg = r.stdout + r.stderr
        import shlex as _shlex
        check("scaffolding into a dir that already has workflows is still refused", r.returncode != 0, msg[-300:])
        check("the refusal names a fresh --out, quoted for the shell",
              f"--out {_shlex.quote(str(out) + '_v2')}" in msg, msg[-400:])
        check("and never prints a deletion command", "rm -rf" not in msg and "rm -r " not in msg, msg[-400:])

    print("  push_queue: an unusable queue dir, lock or state is one message, never a traceback")
    pq = str(ROOT / "push_queue.py")
    with tempfile.TemporaryDirectory() as td:
        notdir = Path(td) / "file_not_dir"
        notdir.write_text("x", encoding = "utf-8")
        env = dict(os.environ, AMD_CI_QUEUE_DIR = str(notdir))
        r = subprocess.run([sys.executable, pq, "status"], capture_output = True, text = True, env = env)
        check("a regular file as the queue dir: status exits 3 with one line, no traceback",
              r.returncode == 3 and "Traceback" not in r.stderr and "cannot be used" in r.stderr, r.stderr[-300:])
        r = subprocess.run([sys.executable, pq, "tick"], capture_output = True, text = True, env = env)
        check("and a tick skips cleanly", r.returncode == 0 and "Traceback" not in r.stderr
              and "skips the tick" in r.stderr, r.stderr[-300:])
        if os.geteuid() != 0:
            qd = Path(td) / "q"
            qd.mkdir()
            (qd / "queue.lock").write_text("", encoding = "utf-8")
            os.chmod(qd / "queue.lock", 0)
            env = dict(os.environ, AMD_CI_QUEUE_DIR = str(qd))
            r = subprocess.run([sys.executable, pq, "status"], capture_output = True, text = True, env = env)
            check("an unopenable queue.lock: status exits 3, no traceback",
                  r.returncode == 3 and "Traceback" not in r.stderr and "queue.lock" in r.stderr, r.stderr[-300:])
            d = Path(td) / "ci"
            _ci_dir(d)
            r = subprocess.run([sys.executable, pq, "submit", "--dir", str(d), "--branch", "b", "--no-wait"],
                               capture_output = True, text = True, env = env)
            check("and submit says NOT QUEUED instead of a traceback",
                  r.returncode == 3 and "NOT QUEUED" in r.stderr and "Traceback" not in r.stderr, r.stderr[-300:])
            os.chmod(qd / "queue.lock", 0o600)

    print("  push_queue: a failing commit hook is never retried as an empty rerun; its bytes never crash the queue")
    with _GitIdentity(), tempfile.TemporaryDirectory() as td:
        remote = Path(td) / "remote.git"
        subprocess.run(["git", "init", "-q", "--bare", str(remote)], check = True)
        d = Path(td) / "ci"
        _ci_dir(d)
        t1 = {"id": "a", "dir": str(d), "branch": "b", "remote": str(remote), "mode": "shared", "os": "linux"}
        check("the first push succeeds", q.push(t1) is True, str(t1))
        first = subprocess.run(["git", "--git-dir", str(remote), "rev-parse", "refs/heads/b"],
                               capture_output = True, text = True).stdout.strip()
        (d / "amd_ci" / "probes" / "p.py").write_text("print(2)\n", encoding = "utf-8")
        hook = d / ".git" / "hooks" / "pre-commit"
        hook.parent.mkdir(parents = True, exist_ok = True)
        hook.write_bytes(b"#!/bin/sh\nprintf 'nothing to commit \\377\\376 bad bytes\\n' >&2\nexit 1\n")
        os.chmod(hook, 0o755)
        t2 = {"id": "b", "dir": str(d), "branch": "b", "remote": str(remote), "mode": "shared", "os": "linux"}
        try:
            ok = q.push(t2)
            crashed = ""
        except Exception as e:  # noqa: BLE001
            ok, crashed = None, f"{type(e).__name__}: {e}"
        after = subprocess.run(["git", "--git-dir", str(remote), "rev-parse", "refs/heads/b"],
                               capture_output = True, text = True).stdout.strip()
        check("a hook that fails and prints 'nothing to commit' with staged changes: the push fails, nothing pushed",
              not crashed and ok is not True and after == first, f"{crashed} ok={ok} {first} -> {after}")
        check("and the failure is booked on the ticket", t2.get("state") == "done" or bool(t2.get("last_error")),
              json.dumps({k: t2.get(k) for k in ("state", "conclusion", "last_error")})[:300])


def test_transcript_fixes_1205b() -> None:
    print("\n2026-12-05 scan: Actions off on the fork, cancel, stale errors, outcomes, scaffold --rerun, per-target upload")
    import io
    from contextlib import redirect_stderr, redirect_stdout
    from types import SimpleNamespace
    q = _load(ROOT / "push_queue.py")
    off_text = ("could not create workflow dispatch event: HTTP 422: Actions has been disabled for this repository. "
                "(https://api.github.com/repos/oobabooga/unsloth/actions/workflows)")
    with tempfile.TemporaryDirectory() as td:
        old_env = os.environ.get("AMD_CI_QUEUE_DIR")
        os.environ["AMD_CI_QUEUE_DIR"] = str(Path(td) / "q")
        real_gh, real_push, real_probe = q._gh, q.push, q.probe_actions
        try:
            # the probe reads GitHub's own text from a gh that fails with it
            q._gh = lambda args: (1, "", "gh: " + off_text + "\n")
            ok, why = q.probe_actions()
            check("probe_actions reads the 422 'Actions has been disabled' answer as off",
                  ok is False and "Actions has been disabled" in why, f"{ok} {why}")
            q._gh = lambda args: (1, "", "HTTP 403: You must have repository read permissions or have the repository "
                                          "Actions policies fine-grained permission.")
            check("and the run list's 403 policy answer too", q.probe_actions()[0] is False)
            q._gh = lambda args: (1, "", "HTTP 502: Bad Gateway")
            check("an unrelated error is unknown, not off", q.probe_actions()[0] is None)
            q._gh = real_gh

            d = Path(td) / "ci"
            _ci_dir(d)
            pushes = []

            def fake_push(t):
                pushes.append(t["id"])
                t["state"], t["pushed_at"] = "pushed", time.time()
                return True
            q.push = fake_push
            with q.locked_state() as st:
                st["tickets"] = [
                    {"id": "w1", "dir": str(d), "branch": "amd-ci-w1", "mode": "shared", "os": "linux", "state": "waiting",
                     "created": time.time(), "user": "u"},
                    {"id": "p1", "dir": str(d), "branch": "amd-ci-p1", "mode": "exclusive", "os": "linux",
                     "state": "pushed", "created": time.time() - 60, "pushed_at": time.time() - 30, "user": "u"}]
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                q.tick(probe = lambda: (False, off_text))
            with q.locked_state() as st:
                u = q.unavailable(st)
                by = {t["id"]: t for t in st["tickets"]}
            check("Actions off: the queue is marked unavailable with reason and since",
                  bool(u) and "disabled" in u["reason"] and u["since"] <= time.time(), str(u))
            check("and nothing is pushed", pushes == [], str(pushes))
            check("a ticket pushed with no run goes back to the front instead of holding its slot to NO_RUN_H",
                  by["p1"]["state"] == "waiting" and by["p1"]["priority"] == -1, str(by["p1"]))
            # a probe that cannot tell keeps it off (no push into a repo last seen disabled)
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                q.tick(probe = lambda: (None, "network"))
            with q.locked_state() as st:
                check("an unknown probe keeps the queue off and pushes nothing", bool(q.unavailable(st)) and pushes == [])

            q.probe_actions = lambda: (False, off_text)
            args = SimpleNamespace(dir = str(d), branch = "amd-ci-new", remote = q.REMOTE, no_wait = True,
                                   max_shared = None, pack = False)
            err = io.StringIO()
            with redirect_stdout(io.StringIO()), redirect_stderr(err):
                rc = q.cmd_submit(args)
            with q.locked_state() as st:
                n = len(st["tickets"])
            check("submit refuses with exit 75 and one line while Actions is off, queueing nothing",
                  rc == 75 and n == 2 and "UNAVAILABLE" in err.getvalue() and err.getvalue().count("\n") == 1,
                  f"rc={rc} n={n} {err.getvalue()!r}")
            out = io.StringIO()
            with redirect_stdout(out):
                q.cmd_status(None)
            check("status shows the outage", "UNAVAILABLE since" in out.getvalue(), out.getvalue())

            # a probe that lists runs clears it, and the queue pushes again
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                q.tick(probe = lambda: (True, ""))
            with q.locked_state() as st:
                cleared = q.unavailable(st) is None
            check("a successful probe clears the outage and the queue pushes again",
                  cleared and "p1" in pushes, f"{cleared} {pushes}")

            # an Actions-off answer seen by a push in the pass marks it global too
            def off_push(t):
                q.note_actions_off("remote: " + off_text)
                return fake_push(t)
            q.push = off_push
            with q.locked_state() as st:
                st["tickets"] = [{"id": "w2", "dir": str(d), "branch": "amd-ci-w2", "mode": "shared", "os": "linux",
                                  "state": "waiting", "created": time.time(), "user": "u"}]
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                q.tick(probe = lambda: (True, ""))
            with q.locked_state() as st:
                check("a push answering 'Actions has been disabled' marks the queue off and requeues it",
                      bool(q.unavailable(st)) and st["tickets"][0]["state"] == "waiting", str(st))
                q.clear_unavailable(st)

            # one waiter's reads serve every waiter: 20 of them ticking on their own clocks read each run once per POLL_S
            q.push, reads, probes = fake_push, [], []
            real_latest, real_rows = q.latest_run, q.branch_runs
            q.branch_runs = lambda branches: {}          # no batch answer: every read goes through latest_run
            q.latest_run = lambda b, since: (reads.append(b), {"databaseId": 7, "status": "in_progress"})[1]
            q.probe_actions = lambda: (probes.append(1), (True, ""))[1]
            with q.locked_state() as st:
                st.pop("probe_ok_at", None)
                st["tickets"] = [{"id": "r1", "dir": str(d), "branch": "amd-ci-r1", "mode": "shared", "os": "linux", "state": "pushed",
                                  "created": time.time() - 60, "pushed_at": time.time() - 50, "user": "u"}]
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                for _ in range(5):
                    q.tick()
            check("five waiters' ticks in a row read the run and probe Actions once", reads == ["amd-ci-r1"] and len(probes) == 1,
                  f"{reads} {len(probes)}")
            with q.locked_state() as st:
                st["tickets"].append({"id": "w9", "dir": str(d), "branch": "amd-ci-w9", "mode": "shared", "os": "linux",
                                      "state": "waiting", "created": time.time(), "user": "u"})
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                q.tick()
            check("a waiting ticket is still pushed at the next tick, without new reads", "w9" in pushes and len(reads) == 1,
                  f"{pushes} {reads}")
            with q.locked_state() as st:
                for t in st["tickets"]:
                    t["pushed_at"] = float(t["pushed_at"]) - 3 * q.POLL_S
                    if t.get("read_at"):
                        t["read_at"] -= q.POLL_S
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                q.tick()
            check("a read older than FRESH_S, and a run never read, are read again", sorted(reads[1:]) == ["amd-ci-r1", "amd-ci-w9"], str(reads))
            q.latest_run, q.branch_runs = real_latest, real_rows

            # cancel: own ticket, another user's only with --force, a started run cancelled, a stale tick copy loses
            calls = []
            q._gh = lambda args: (calls.append(args), (0, "", ""))[1]
            me = __import__("getpass").getuser()
            with q.locked_state() as st:
                st["tickets"] = [
                    {"id": "aaaa1111", "branch": "amd-ci-mine", "state": "running", "run_id": 42, "user": me,
                     "mode": "exclusive", "os": "linux", "created": time.time()},
                    {"id": "bbbb2222", "branch": "amd-ci-theirs", "state": "waiting", "user": "someone-else",
                     "mode": "exclusive", "os": "linux", "created": time.time()}]
                stale = json.loads(json.dumps(st["tickets"]))
            o, e = io.StringIO(), io.StringIO()
            with redirect_stdout(o), redirect_stderr(e):
                rc_theirs = q.cmd_cancel(SimpleNamespace(ticket = "amd-ci-theirs", force = False))
                rc_mine = q.cmd_cancel(SimpleNamespace(ticket = "aaaa", force = False))
            q._save(stale)   # a tick that read the tickets before the cancel writes its copy back
            with q.locked_state() as st:
                by = {t["id"]: t for t in st["tickets"]}
            check("cancel refuses another user's ticket without --force", rc_theirs == 2 and by["bbbb2222"]["state"] == "waiting",
                  e.getvalue())
            check("cancel withdraws its own ticket and cancels its run, and a stale tick copy cannot revive it",
                  rc_mine == 0 and by["aaaa1111"]["state"] == "done" and by["aaaa1111"]["conclusion"] == "cancelled_by_user"
                  and ["run", "cancel", "42", "-R", q.HOST_REPO] in calls, f"{by['aaaa1111']} {calls}")
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                rc_force = q.cmd_cancel(SimpleNamespace(ticket = "bbbb2222", force = True))
                rc_none = q.cmd_cancel(SimpleNamespace(ticket = "nope", force = False))
            check("--force cancels another user's ticket; an unknown one exits 1", rc_force == 0 and rc_none == 1)
            help_out = subprocess.run([sys.executable, str(ROOT / "push_queue.py"), "cancel", "--help"],
                                      capture_output = True, text = True)
            check("`push_queue.py cancel` is a subcommand", help_out.returncode == 0 and "--force" in help_out.stdout,
                  help_out.stderr[-200:])
        finally:
            q._gh, q.push, q.probe_actions = real_gh, real_push, real_probe
            if old_env is None:
                os.environ.pop("AMD_CI_QUEUE_DIR", None)
            else:
                os.environ["AMD_CI_QUEUE_DIR"] = old_env

    # a successful push clears the last push error that `status` would otherwise keep showing
    with _GitIdentity(), tempfile.TemporaryDirectory() as td:
        remote = Path(td) / "remote.git"
        subprocess.run(["git", "init", "-q", "--bare", str(remote)], check = True)
        d = Path(td) / "ci"
        _ci_dir(d)
        t = {"id": "a", "dir": str(d), "branch": "b", "remote": str(remote), "mode": "shared", "os": "linux",
             "push_failures": 1, "last_error": "nothing to commit"}
        with redirect_stdout(io.StringIO()):
            ok = q.push(t)
        check("a successful push drops the earlier last_error", ok is True and "last_error" not in t, str(t))

    # outcomes: harness error vs regression found vs pass vs diagnostic
    ann = ROOT / "lib" / "announce.py"
    with tempfile.TemporaryDirectory() as td:
        def run_ann(verdict, env = None, diag = None):
            o = Path(td) / f"o{len(list(Path(td).iterdir()))}"
            o.mkdir()
            if verdict:
                v = {"verdict": verdict, "why": "w", "mode": "regression"}
                if diag is not None:
                    v["diagnostic"] = diag
                (o / "verdict.json").write_text(json.dumps(v), encoding = "utf-8")
            summ = o / "summary.md"
            p = subprocess.run([sys.executable, str(ann), str(o)], capture_output = True, text = True,
                               env = {**{k: v for k, v in os.environ.items() if k != "AMD_CI_DIAGNOSTIC"},
                                      "GITHUB_STEP_SUMMARY": str(summ), **(env or {})})
            got = json.loads((o / "outcome.json").read_text(encoding = "utf-8"))["outcome"] if (o / "outcome.json").is_file() else None
            return p.returncode, got, p.stdout, summ.read_text(encoding = "utf-8") if summ.is_file() else ""
        rc, got, out, summ = run_ann(None)
        check("no verdict: HARNESS_ERROR, job fails", rc == 1 and got == "HARNESS_ERROR" and "HARNESS_ERROR" in summ, out)
        rc, got, out, _ = run_ann("VOID")
        check("VOID: HARNESS_ERROR, job fails", rc == 1 and got == "HARNESS_ERROR", out)
        rc, got, out, summ = run_ann("REGRESSION")
        check("REGRESSION: REGRESSION_FOUND, in the annotation title and the summary, job green",
              rc == 0 and got == "REGRESSION_FOUND" and "title=AMD CI outcome: REGRESSION_FOUND" in out
              and "REGRESSION_FOUND" in summ, out)
        rc, got, _, _ = run_ann("NO_REGRESSION")
        check("NO_REGRESSION: PASS", rc == 0 and got == "PASS")
        rc, got, out, _ = run_ann("INCONCLUSIVE", env = {"AMD_CI_DIAGNOSTIC": "1"})
        check("a --diagnostic run that completed is DIAGNOSTIC and green whatever its verdict",
              rc == 0 and got == "DIAGNOSTIC", out)
        rc, got, _, _ = run_ann("REGRESSION", diag = True)
        check("criteria DIAGNOSTIC = True (verdict.json) reads DIAGNOSTIC too", rc == 0 and got == "DIAGNOSTIC")
        rc, got, _, _ = run_ann(None, env = {"AMD_CI_DIAGNOSTIC": "1"})
        check("a diagnostic run with no verdict is still a HARNESS_ERROR", rc == 1 and got == "HARNESS_ERROR")

        # batch summary carries the outcome per target
        root = Path(td) / "batch"
        for lab, v in (("t1", "REGRESSION"), ("t2", "NO_REGRESSION")):
            (root / lab / "gpu").mkdir(parents = True)
            (root / lab / "gpu" / "verdict.json").write_text(json.dumps({"verdict": v, "why": "w"}), encoding = "utf-8")
        p = subprocess.run([sys.executable, str(ROOT / "lib" / "batch_summary.py"), "--out-root", str(root), "--kind", "gpu",
                            "t1=1", "t2=2", "t3=3"], capture_output = True, text = True)
        rows = {r["label"]: r["outcome"] for r in json.loads((root / "batch_summary.json").read_text(encoding = "utf-8"))}
        check("batch_summary: one outcome per target, a missing one is a HARNESS_ERROR",
              p.returncode == 1 and rows == {"t1": "REGRESSION_FOUND", "t2": "PASS", "t3": "HARNESS_ERROR"}, str(rows))

    # scaffold --rerun reuses the output and branch and bumps the attempt; --diagnostic marks the run
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "ci_win"
        first = _scaffold(["--pr", "1", "--no-suites", "--out", str(out), "--branch", "amd-ci-aw1-win"])
        subprocess.run(["git", "init", "-q", str(out)], check = True)
        again = _scaffold(["--pr", "1", "--no-suites", "--out", str(out), "--branch", "amd-ci-aw1-win"])
        check("a second scaffold into the same out is refused and names --rerun",
              first.returncode == 0 and again.returncode != 0 and "--rerun" in again.stderr, again.stderr[-300:])
        rr = _scaffold(["--pr", "1", "--no-suites", "--out", str(out), "--rerun", "--diagnostic"])
        wfs = sorted((out / ".github" / "workflows").iterdir())
        mf = json.loads((out / "amd_ci_batch.json").read_text(encoding = "utf-8"))
        text = wfs[0].read_text(encoding = "utf-8") if wfs else ""
        check("--rerun rewrites the same branch's workflow in place, attempt 2 in the run name and manifest",
              rr.returncode == 0 and [w.name for w in wfs] == ["amd-ci-aw1-win.yml"] and mf.get("attempt") == 2
              and '(attempt 2)"' in text.splitlines()[0] and (out / ".git").is_dir(), rr.stdout[-300:] + rr.stderr[-300:])
        check("--diagnostic sets AMD_CI_DIAGNOSTIC in the workflow env", 'AMD_CI_DIAGNOSTIC: "1"' in text)
        rr3 = _scaffold(["--pr", "1", "--no-suites", "--out", str(out), "--rerun"])
        mf = json.loads((out / "amd_ci_batch.json").read_text(encoding = "utf-8"))
        check("a third --rerun is attempt 3", rr3.returncode == 0 and mf.get("attempt") == 3, rr3.stderr[-200:])
        other = _scaffold(["--pr", "1", "--no-suites", "--out", str(out), "--rerun", "--branch", "amd-ci-other"])
        check("--rerun refuses a different --branch", other.returncode != 0, other.stdout[-200:])
        (out / ".github" / "workflows" / "foreign.yml").write_text("on: push\n", encoding = "utf-8")
        foreign = _scaffold(["--pr", "1", "--no-suites", "--out", str(out), "--rerun"])
        check("--rerun refuses a dir holding a workflow it did not write", foreign.returncode != 0
              and (out / ".github" / "workflows" / "foreign.yml").is_file(), foreign.stderr[-200:])
        bare = Path(td) / "plain"
        (bare / ".github" / "workflows").mkdir(parents = True)
        (bare / ".github" / "workflows" / "ci.yml").write_text("on: push\n", encoding = "utf-8")
        nb = _scaffold(["--pr", "1", "--out", str(bare), "--rerun"])
        check("--rerun refuses a repo with no scaffold manifest", nb.returncode != 0, nb.stderr[-200:])

        # a batch uploads each target's out/<label>/ as soon as it finishes
        b = Path(td) / "batch"
        r = _scaffold(["--pr", "1,2", "--no-suites", "--out", str(b), "--branch", "amd-ci-b"])
        text = (b / ".github" / "workflows" / "amd-ci-b.yml").read_text(encoding = "utf-8")
        check("a gpu_batch uploads every target's own out dir right after its Differential",
              r.returncode == 0 and all(f"name: batch-gpu-{lab}\n" in text and f"/out/{lab}\n" in text for lab in ("t1", "t2"))
              and text.index("Upload t1") < text.index("Differential (t2"), r.stdout[-300:])


def test_transcript_fixes_1206() -> None:
    print("\n2026-12-06 scan: unsloth-zoo profile, probe argv, test root, criteria path, Windows UTF-8, "
          "submit --no-wait, cancel-pending")
    import io
    from contextlib import redirect_stderr, redirect_stdout
    from types import SimpleNamespace
    import yaml
    scaffold = _load(ROOT / "scaffold.py")
    lint = _load(ROOT / "lib" / "lint_workflow.py")

    def codes(text: str) -> list[str]:
        with tempfile.TemporaryDirectory() as td:
            f = Path(td) / "w.yml"
            f.write_text(text, encoding = "utf-8")
            return [c for c, _, _ in lint.lint_workflow(f)]

    def run(args: list[str], td: str, branch: str = "b"):
        out = Path(td) / "ci"
        r = subprocess.run([sys.executable, str(ROOT / "scaffold.py"), "--out", str(out), "--branch", branch, *args],
                           capture_output = True, text = True)
        wf = out / ".github" / "workflows" / f"{branch}.yml"
        return r, (wf.read_text(encoding = "utf-8") if wf.is_file() else ""), out

    # --- issue 2: the unsloth-zoo profile
    check("is_zoo reads owner/name, URL and .git forms",
          all(scaffold.is_zoo(x) for x in ("unslothai/unsloth-zoo", "https://github.com/unslothai/unsloth-zoo.git",
                                           "git@github.com:unslothai/unsloth_zoo.git"))
          and not scaffold.is_zoo("unslothai/unsloth") and not scaffold.is_zoo("https://github.com/unslothai/llama.cpp"))
    with tempfile.TemporaryDirectory() as td:
        r, text, out = run(["--pr", "3366", "--repo", "unslothai/unsloth-zoo"], td)
        doc = yaml.safe_load(text) if text else {}
        jobs = doc.get("jobs") or {}
        check("zoo: scaffold succeeds and lints clean", r.returncode == 0 and "0 error-level" in r.stdout,
              (r.stdout + r.stderr)[-400:])
        check("zoo: no job runs install.sh", "bash install.sh" not in text and "E112" not in codes(text))
        check("zoo: suites and gpu get ROCm torch from AMD's gfx1151 index through the host cache's torch venv",
              text.count(scaffold.ZOO_ROCM_INDEX) == 2 and text.count('host_cache.py" torch-venv') == 2
              and "W108" not in codes(text))
        check("zoo: unsloth from main and the zoo head tree are installed in both jobs",
              text.count(scaffold.ZOO_UNSLOTH) == 4 and text.count('install -q "$AMD_CI_WORK/states/head"') == 2)
        check("zoo: UNSLOTH_IS_PRESENT=1 on suites and gpu",
              all(str((jobs.get(k) or {}).get("env", {}).get("UNSLOTH_IS_PRESENT")) == "1" for k in ("suites", "gpu")))
        check("zoo: the gpu job gates on ROCm torch before the setup check",
              0 < text.find("--require rocm gpu") < text.find("amd_setup_check.py"))
        check("zoo: tests are relative to the checkout root in both Differentials",
              text.count("--tests tests/ --subdir .") == 2, text[text.find("--tests"):][:80])
        mf = json.loads((out / "amd_ci_batch.json").read_text(encoding = "utf-8"))
        check("zoo: the manifest names its install profile (packing keeps profiles apart)",
              mf.get("profile") == "unsloth-zoo")
    with tempfile.TemporaryDirectory() as td:
        r, text, _ = run(["--pr", "3366", "--repo", "unslothai/unsloth-zoo", "--no-studio", "--no-suites"], td)
        check("zoo + --no-studio (the old workaround) still scaffolds, with the profile",
              r.returncode == 0 and "bash install.sh" not in text and "UNSLOTH_IS_PRESENT" in text, (r.stdout + r.stderr)[-300:])
    with tempfile.TemporaryDirectory() as td:
        r, _, _ = run(["--pr", "3366", "--repo", "unslothai/unsloth-zoo", "--windows"], td)
        check("zoo on Windows without --windows-rocm-torch is refused",
              r.returncode != 0 and "--windows-rocm-torch" in (r.stdout + r.stderr))
    with tempfile.TemporaryDirectory() as td:
        r, text, _ = run(["--pr", "3366", "--repo", "unslothai/unsloth-zoo", "--windows", "--windows-rocm-torch",
                          "torch[device-gfx1151]==2.11.0+rocm7.14.0"], td)
        doc = yaml.safe_load(text) if text else {}
        win = (doc.get("jobs") or {}).get("windows") or {}
        check("zoo Windows: scaffold succeeds", r.returncode == 0, (r.stdout + r.stderr)[-300:])
        check("zoo Windows: UNSLOTH_IS_PRESENT on the job, unsloth required by the setup check, installed before it",
              str((win.get("env") or {}).get("UNSLOTH_IS_PRESENT")) == "1" and "--unsloth required" in text
              and 0 < text.find(scaffold.ZOO_UNSLOTH) < text.find("amd_setup_check.py"))
    with tempfile.TemporaryDirectory() as td:
        bf = Path(td) / "t.json"
        bf.write_text(json.dumps([{"pr": 1}, {"pr": 2, "repo": "unslothai/unsloth-zoo"}]), encoding = "utf-8")
        r, _, _ = run(["--batch", str(bf)], td)
        check("a batch mixing zoo and unsloth targets is refused", r.returncode != 0 and "unsloth-zoo" in r.stderr)

    zoo_wf = ('on: push\nenv:\n  UPSTREAM: "https://github.com/unslothai/unsloth-zoo"\njobs:\n  gpu:\n'
              '    runs-on: [self-hosted, Linux, strix-halo, devlab-dispatch]\n    env:\n      UNSLOTH_IS_PRESENT: "1"\n'
              '    steps:\n      - name: Env\n        run: |\n          bash install.sh --local\n'
              '      - name: Differential\n        run: |\n          python amd_ci/lib/differential.py --probe x\n')
    check("lint E112: install.sh in an unsloth-zoo workflow", "E112" in codes(zoo_wf))
    check("lint W107: a zoo probe without UNSLOTH_IS_PRESENT",
          "W107" in codes(zoo_wf.replace('    env:\n      UNSLOTH_IS_PRESENT: "1"\n', "")))
    check("lint: neither for an unsloth workflow",
          not {"E112", "W107"} & set(codes(zoo_wf.replace("unsloth-zoo", "unsloth"))))

    # --- issue 3: Windows UTF-8 mode
    with tempfile.TemporaryDirectory() as td:
        r, text, out = run(["--pr", "1", "--windows"], td)
        env = (yaml.safe_load(text) or {}).get("env") or {}
        check("Windows template: PYTHONUTF8=1 and PYTHONIOENCODING=utf-8",
              str(env.get("PYTHONUTF8")) == "1" and str(env.get("PYTHONIOENCODING")).lower() == "utf-8")
        check("lint: the Windows template has no W106", "W106" not in codes(text))
        check("lint W106: a Windows job running Python without UTF-8 mode",
              "W106" in codes(text.replace('  PYTHONUTF8: "1"\n', "")))
        bf = Path(td) / "t.json"
        bf.write_text(json.dumps([{"pr": 1}, {"pr": 2}]), encoding = "utf-8")
        r2, text2, _ = run(["--batch", str(bf), "--windows"], str(Path(td) / "m"))
        check("a multi-target Windows workflow keeps UTF-8 mode", r2.returncode == 0 and 'PYTHONUTF8: "1"' in text2,
              (r2.stdout + r2.stderr)[-300:])

    # --- issue 3: probe argv (--tests went to someone's subnormal_pytest_probe.py)
    check("only the shipped pytest_probe.py is the pytest probe",
          scaffold.is_pytest_probe("amd_ci/probes/pytest_probe.py")
          and not scaffold.is_pytest_probe("amd_ci/probes/subnormal_pytest_probe.py"))
    strict = "import argparse\nap = argparse.ArgumentParser()\nap.add_argument('--state')\nap.add_argument('--checkout')\n" \
             "ap.add_argument('--out')\nap.add_argument('--steps')\nargs = ap.parse_args()\n"
    check("probe_argv_problem: an undefined flag to a strict parse_args probe",
          bool(scaffold.probe_argv_problem(strict, ["--tests", "tests/"])))
    check("probe_argv_problem: a defined flag, a prefix, or parse_known_args pass",
          scaffold.probe_argv_problem(strict, ["--steps", "3"]) is None
          and scaffold.probe_argv_problem(strict, ["--ste=3"]) is None
          and scaffold.probe_argv_problem(strict.replace("parse_args()", "parse_known_args()"), ["--tests", "x"]) is None)
    with tempfile.TemporaryDirectory() as td:
        ov = Path(td) / "ov" / "probes"
        ov.mkdir(parents = True)
        (ov / "subnormal_pytest_probe.py").write_text(strict, encoding = "utf-8")
        r, text, _ = run(["--pr", "21740", "--overlay", str(ov.parent), "--no-suites",
                          "--probe", "amd_ci/probes/subnormal_pytest_probe.py"], td)
        gpu_diff = text[text.find("  gpu:"):]
        check("a custom *_pytest_probe.py is not handed --tests", r.returncode == 0 and "--tests" not in gpu_diff,
              (r.stdout + r.stderr)[-300:])
    with tempfile.TemporaryDirectory() as td:
        ov = Path(td) / "ov" / "probes"
        ov.mkdir(parents = True)
        (ov / "mine.py").write_text(strict, encoding = "utf-8")
        r, text, _ = run(["--pr", "21740", "--overlay", str(ov.parent), "--no-suites",
                          "--probe", "amd_ci/probes/mine.py", "--probe-args", "--tests tests/"], td)
        check("scaffold refuses probe args the probe's strict argparse rejects, writing no workflow",
              r.returncode != 0 and "--tests" in r.stderr and not text, (r.stdout + r.stderr)[-300:])

    # --- issue 3: the test root
    check("default test root: studio/backend for unsloth, the checkout root elsewhere",
          scaffold.default_test_root("https://github.com/unslothai/unsloth") == scaffold.PYTEST_SUBDIR
          and scaffold.default_test_root("unslothai/unsloth-zoo") == "."
          and scaffold.default_test_root("https://github.com/unslothai/llama.cpp") == ".")
    with tempfile.TemporaryDirectory() as td:
        r, text, _ = run(["--pr", "1"], td)
        check("an unslothai/unsloth workflow is unchanged (no --subdir)", r.returncode == 0 and "--subdir" not in text)
    with tempfile.TemporaryDirectory() as td:
        r, text, out = run(["--pr", "1", "--test-root", ".", "--tests", "tests/test_x.py"], td)
        mf = json.loads((out / "amd_ci_batch.json").read_text(encoding = "utf-8")) if r.returncode == 0 else {}
        check("--test-root . reaches both pytest Differentials and the manifest",
              text.count("--tests tests/test_x.py --subdir .") == 2
              and (mf.get("targets") or [{}])[0].get("test_root") == ".", (r.stdout + r.stderr)[-300:])
    with tempfile.TemporaryDirectory() as td:
        r, _, _ = run(["--pr", "1", "--test-root", "studio/frontend", "--tests", "studio/frontend/tests/x.py"], td)
        check("the prefix refusal follows --test-root", r.returncode != 0 and "'tests/x.py'" in r.stderr, r.stderr[-200:])
    with tempfile.TemporaryDirectory() as td:
        co = Path(td) / "co"
        (co / "tests").mkdir(parents = True)
        (co / "tests" / "test_a.py").write_text("def test_a():\n    pass\n", encoding = "utf-8")
        (co / "studio" / "backend").mkdir(parents = True)
        obs = Path(td) / "obs.json"
        subprocess.run([sys.executable, str(ROOT / "probes" / "pytest_probe.py"), "--state", "base", "--checkout",
                        str(co), "--out", str(obs), "--tests", "tests/test_a.py"], capture_output = True, text = True)
        o = json.loads(obs.read_text(encoding = "utf-8")) if obs.is_file() else {}
        crit = _load(ROOT / "criteria" / "pytest_no_regression.py")
        gates = crit.gates({"base": o, "head": o})
        check("pytest probe: tests at the checkout root but not under --subdir say HARNESS and the fix",
              "HARNESS" in str(o.get("error")) and "--test-root ." in str(o.get("error")), str(o)[:300])
        check("and the zero-collected gate fails with that evidence (INCONCLUSIVE, so HARNESS_ERROR)",
              any(not ok and "HARNESS" in ev for _, ok, ev in gates), str(gates)[:300])

    # --- issue 3: criteria path outside amd_ci/
    with tempfile.TemporaryDirectory() as td:
        r, text, out = run(["--pr", "1", "--no-suites", "--criteria", "criteria/pytest_no_regression.py"], td)
        check("a toolkit criteria named without amd_ci/ is resolved into the branch",
              r.returncode == 0 and "--criteria amd_ci/criteria/pytest_no_regression.py" in text, (r.stdout + r.stderr)[-300:])
    q = _load(ROOT / "push_queue.py")
    wf = "jobs:\n  gpu:\n    steps:\n      - run: python amd_ci/lib/differential.py --probe amd_ci/probes/p.py " \
         "--criteria criteria/llama_route_unchanged.py\n"
    why = q.nothing_to_test({".github/workflows/b.yml", "amd_ci/probes/p.py", "amd_ci/lib/differential.py"}, [wf])
    check("push_queue refuses a branch whose --criteria file (outside amd_ci/) it does not carry",
          bool(why) and "criteria/llama_route_unchanged.py" in why, str(why))
    wf_win = 'jobs:\n  w:\n    steps:\n      - run: |\n          & $py x --probe "$env:GITHUB_WORKSPACE/amd_ci/probes/p.py" `\n' \
             '            --criteria "$env:GITHUB_WORKSPACE/my/c.py"\n'
    check("and reads PowerShell's $env:GITHUB_WORKSPACE/ form", "my/c.py" in q.workflow_refs([wf_win]))

    # --- issue 4: submit --no-wait returns at once; wait drives it
    with tempfile.TemporaryDirectory() as td:
        old_env = os.environ.get("AMD_CI_QUEUE_DIR")
        os.environ["AMD_CI_QUEUE_DIR"] = str(Path(td) / "q")
        real = (q.tick, q.spawn_driver, q._gh, q.latest_run, q.POLL_S)
        try:
            d = Path(td) / "ci"
            _ci_dir(d)
            ticks, spawned = [], []
            q.tick = lambda *a, **k: ticks.append(1)
            q.spawn_driver = lambda tid, ms = None: (spawned.append(tid), str(Path(td) / "drv.log"))[1]
            o = io.StringIO()
            t0 = time.time()
            with redirect_stdout(o), redirect_stderr(io.StringIO()):
                rc = q.cmd_submit(SimpleNamespace(dir = str(d), branch = "amd-ci-nw", remote = q.REMOTE, no_wait = True,
                                                  wait = False, max_shared = None, pack = False))
            with q.locked_state() as st:
                t = next(x for x in st["tickets"] if x["branch"] == "amd-ci-nw")
            check("submit --no-wait returns 0 at once, the ticket queued, no tick in the foreground",
                  rc == 0 and t["state"] == "waiting" and not ticks and time.time() - t0 < 30, f"rc={rc} {t['state']} {ticks}")
            check("and starts a background driver and prints the position and how to follow",
                  spawned == [t["id"]] and "position 1" in o.getvalue() and f"wait {t['id']}" in o.getvalue(), o.getvalue())
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                rc_both = q.cmd_submit(SimpleNamespace(dir = str(d), branch = "x", remote = q.REMOTE, no_wait = True,
                                                       wait = True, max_shared = None, pack = False))
            check("--wait with --no-wait is refused", rc_both == 2)

            def push_tick(*a, **k):
                with q.locked_state() as st:
                    for x in st["tickets"]:
                        if x["state"] == "waiting":
                            x.update(state = "pushed", pushed_at = time.time())
            q.tick, q.POLL_S = push_tick, 0
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                rc_w = q.cmd_wait(SimpleNamespace(ticket = t["id"], until = "pushed", max_shared = None,
                                                  through_outage = False))
            check("`wait <id> --until pushed` ticks until it is pushed, then exits 0", rc_w == 0)
            help_out = subprocess.run([sys.executable, str(ROOT / "push_queue.py"), "wait", "--help"],
                                      capture_output = True, text = True)
            check("`push_queue.py wait` is a subcommand", help_out.returncode == 0 and "--until" in help_out.stdout)

            # --- issue 6: cancel keeps a pending marker when there is no run yet, or GitHub refuses
            me = __import__("getpass").getuser()
            with q.locked_state() as st:
                st["tickets"] = [
                    {"id": "cccc3333", "branch": "amd-ci-norun", "state": "pushed", "pushed_at": time.time(), "user": me,
                     "mode": "exclusive", "os": "linux", "created": time.time()},
                    {"id": "dddd4444", "branch": "amd-ci-limited", "state": "running", "run_id": 77, "user": me,
                     "mode": "shared", "os": "linux", "created": time.time()}]
            q.latest_run = lambda branch, since: None
            q._gh = lambda args: (1, "", "HTTP 403: You have exceeded a secondary rate limit")
            o = io.StringIO()
            with redirect_stdout(o), redirect_stderr(io.StringIO()):
                rc1 = q.cmd_cancel(SimpleNamespace(ticket = "amd-ci-norun", force = False))
                rc2 = q.cmd_cancel(SimpleNamespace(ticket = "amd-ci-limited", force = False))
            with q.locked_state() as st:
                pend = dict(st.get("cancel_pending") or {})
                by = {x["id"]: x for x in st["tickets"]}
            check("cancel with no run yet / a refused gh keeps a cancel-pending marker for each and says so",
                  rc1 == 0 and rc2 == 0 and set(pend) == {"cccc3333", "dddd4444"} and o.getvalue().count("CANCEL PENDING") == 2
                  and by["cccc3333"]["conclusion"] == "cancelled_by_user", f"{pend} {o.getvalue()}")
            o = io.StringIO()
            with redirect_stdout(o):
                q.cmd_status(None)
            check("status lists the cancel-pending markers", o.getvalue().count("cancel-pending") == 2, o.getvalue())
            # next tick: the run appeared (cancelled), the rate limit persists for the other
            calls = []
            q.latest_run = lambda branch, since: {"databaseId": 99, "status": "queued"} if branch == "amd-ci-norun" else None

            def gh(args):
                calls.append(args)
                return (0, "", "") if args[2] == "99" else (1, "", "HTTP 403: secondary rate limit")
            q._gh = gh
            with redirect_stdout(io.StringIO()):
                q.retry_cancels()
            with q.locked_state() as st:
                pend = dict(st.get("cancel_pending") or {})
            check("a tick cancels the run that appeared later and drops its marker; the refused one stays",
                  ["run", "cancel", "99", "-R", q.HOST_REPO] in calls and set(pend) == {"dddd4444"}
                  and pend["dddd4444"]["attempts"] == 2, f"{pend} {calls}")
            q._gh, seen = (lambda args: (0, "", "")), []
            with redirect_stdout(io.StringIO()):
                q.retry_cancels()
            with q.locked_state() as st:
                check("once GitHub accepts the cancel the marker is gone", not st.get("cancel_pending"))
                st["cancel_pending"] = {"old": {"branch": "amd-ci-old", "since": 0, "requested": time.time() - 365 * 86400}}
            q.latest_run = lambda branch, since: None
            with redirect_stdout(io.StringIO()):
                q.retry_cancels()
            with q.locked_state() as st:
                check("a marker whose run never appeared is given up after CANCEL_PENDING_H", not st.get("cancel_pending"))
                st["cancel_pending"] = {"slow": {"branch": "amd-ci-slow", "since": 0, "requested": 1000.0}}
            asked = [t for t in range(1000, 1000 + 4 * 3600, 27)
                     if q.retry_cancels(float(t), lambda e, t=t: seen.append(t) or ("no_run", "no run yet")) is None or seen[-1:] == [t]]
            with q.locked_state() as st:
                left = st.pop("cancel_pending")["slow"]["attempts"]
            check("a marker that waits is asked at every tick at first and every 10 min at the latest, not 534 times in 4 h",
                  left == len(asked) == len(seen) < 60 and seen[:3] == [1000, 1027, 1054]
                  and max(b - a for a, b in zip(seen, seen[1:])) <= 627, f"{left} {seen[:8]}")
            tick_src = (ROOT / "push_queue.py").read_text(encoding = "utf-8")
            body = tick_src[tick_src.find("def tick("):tick_src.find("def _save(")]
            check("tick() retries pending cancels (after the Actions probe passed)",
                  "retry_cancels()" in body and body.find("retry_cancels()") > body.find("ok, why = probe()"))
        finally:
            q.tick, q.spawn_driver, q._gh, q.latest_run, q.POLL_S = real
            if old_env is None:
                os.environ.pop("AMD_CI_QUEUE_DIR", None)
            else:
                os.environ["AMD_CI_QUEUE_DIR"] = old_env


def test_cancel_403_is_final() -> None:
    print("\npush_queue: a 403 admin-rights refusal on cancel is final, not retried")
    import io
    from contextlib import redirect_stderr, redirect_stdout
    from types import SimpleNamespace
    q = _load(ROOT / "push_queue.py")
    old_env = os.environ.get("AMD_CI_QUEUE_DIR")
    try:
        with tempfile.TemporaryDirectory() as td:
            os.environ["AMD_CI_QUEUE_DIR"] = td
            me = __import__("getpass").getuser()
            with q.locked_state() as st:
                st["tickets"] = [{"id": "eeee5555", "branch": "amd-ci-fork", "state": "running", "run_id": 55,
                                  "user": me, "mode": "shared", "os": "linux", "created": time.time()}]
            calls = []
            msg = "HTTP 403: Must have admin rights to Repository. (https://api.github.com/repos/x/runs/55/cancel)"

            def gh(args):
                calls.append(args)
                return 1, "", msg
            q._gh = gh
            o = io.StringIO()
            with redirect_stdout(o), redirect_stderr(io.StringIO()):
                rc = q.cmd_cancel(SimpleNamespace(ticket = "amd-ci-fork", force = False))
            with q.locked_state() as st:
                pend = dict(st.get("cancel_pending") or {})
            want = f"this login cannot cancel runs on {q.HOST_REPO}; ask the fork owner"
            check("cancel refused with 403 admin rights prints one line and keeps no marker",
                  rc == 0 and want in o.getvalue() and "CANCEL PENDING" not in o.getvalue() and not pend
                  and len(calls) == 1, f"{o.getvalue()} {pend} {calls}")
            with q.locked_state() as st:
                st["cancel_pending"] = {"eeee5555": {"id": "eeee5555", "branch": "amd-ci-fork", "run_id": 55,
                                                     "requested": time.time(), "attempts": 1}}
            o = io.StringIO()
            with redirect_stdout(o):
                lines = q.retry_cancels()
            with q.locked_state() as st:
                gone = not st.get("cancel_pending")
            with redirect_stdout(io.StringIO()):
                again = q.retry_cancels()
            check("a pending marker refused with 403 is dropped after one attempt, with the message, no retry",
                  gone and lines == [want] and again == [] and len(calls) == 2, f"{lines} {again} {calls}")
    finally:
        if old_env is None:
            os.environ.pop("AMD_CI_QUEUE_DIR", None)
        else:
            os.environ["AMD_CI_QUEUE_DIR"] = old_env


def test_scan_1208_fixes() -> None:
    print("\nscan 1208: PR-added tests carried into the base; the exclusive lane is fair across owners")
    with tempfile.TemporaryDirectory() as td:
        base, head = Path(td) / "base", Path(td) / "head"
        (base / "studio" / "backend").mkdir(parents = True)
        ht = head / "studio" / "backend" / "tests"
        ht.mkdir(parents = True)
        (ht / "conftest.py").write_text("import pytest\n@pytest.fixture\ndef seven():\n    return 7\n")
        (ht / "test_new.py").write_text("def test_n(seven):\n    assert seven == 7\n")
        out = Path(td) / "obs.json"
        env = dict(os.environ, AMD_CI_STATE_CHECKOUTS = json.dumps({"base": str(base), "head": str(head)}))
        subprocess.run([sys.executable, str(ROOT / "probes" / "pytest_probe.py"), "--state", "base",
                        "--checkout", str(base), "--out", str(out), "--tests", "tests/test_new.py"],
                       capture_output = True, env = env)
        obs = json.loads(out.read_text())
        check("#1 a base with none of the PR-added tests runs the head's copies",
              obs.get("carried_from_head") == ["tests/test_new.py"] and obs.get("n_passed") == 1, str(obs)[:400])
        check("#1 with the head's conftest it needs, never overwriting the base's",
              (base / "studio" / "backend" / "tests" / "conftest.py").is_file())
        crit = _load(ROOT / "criteria" / "pytest_no_regression.py")
        check("#1 the table says the base ran the head's copies", "HEAD's copies" in crit.table({"base": obs, "head": obs}))
        base2 = Path(td) / "base2"
        (base2 / "studio" / "backend").mkdir(parents = True)
        out2 = Path(td) / "obs2.json"
        subprocess.run([sys.executable, str(ROOT / "probes" / "pytest_probe.py"), "--state", "base",
                        "--checkout", str(base2), "--out", str(out2), "--tests", "tests/test_new.py", "--no-carry"],
                       capture_output = True, env = env)
        o2 = json.loads(out2.read_text())
        gates = crit.gates({"base": o2, "head": obs})
        check("#1 with nothing carried the base arm is a HARNESS error and a failed gate, never a pass",
              "HARNESS" in (o2.get("error") or "") and not all(ok for _, ok, _ in gates), str(o2)[:300])
        dsrc = (ROOT / "lib" / "differential.py").read_text(encoding = "utf-8")
        check("#1 differential.py hands probes every state's checkout", 'env["AMD_CI_STATE_CHECKOUTS"]' in dsrc)

    q = _load(ROOT / "push_queue.py")
    def T(i, ws, created, state = "waiting", pushed_at = None, prio = 0):
        return dict({"id": i, "mode": "exclusive", "state": state, "os": "linux", "created": created,
                     "dir": f"/mnt/disks/x/ubuntu/workspace_{ws}/ci", "user": "ubuntu", "branch": f"b-{i}",
                     "priority": prio}, **({"pushed_at": pushed_at} if pushed_at else {}))
    check("#2 owner is user/workspace from the dir", q.owner(T("a", 81, 0)) == "ubuntu/workspace_81")
    sweep = [T("run", 81, 0, "running", pushed_at = 10)] + [T(f"s{i}", 81, 1 + i) for i in range(5)] \
        + [T("other", 6, 50)]
    check("#2 another workspace's ticket goes before the rest of a running sweep", q.plan(sweep) == ["other"],
          str(q.plan(sweep)))
    served = [T("a1", 81, 1), T("a2", 81, 2), T("b1", 6, 3), T("b2", 6, 4),
              T("old", 81, 0, "done", pushed_at = 5), T("older", 6, 0, "done", pushed_at = 4)]
    got = [t["id"] for t in q.exclusive_order(served, q.GPU_GROUP)]
    check("#2 round robin: one turn per owner per round, least recently served first",
          got == ["b1", "a1", "b2", "a2"], str(got))
    ev = sweep + [T("ev", 81, 99, prio = -1)]
    check("#2 an evicted ticket still goes first", q.plan(ev) == ["ev"], str(q.plan(ev)))
    one = [T("x", 1, 1), T("y", 1, 2)]
    check("#2 a single owner keeps FIFO", q.plan(one) == ["x"])
    line = q.lane_line(sweep, "other", now = 70)
    check("#2 submit names the lane holder and who is ahead",
          line is not None and "b-run" in line and "0 ahead" in line, str(line))
    line = q.lane_line(sweep, "s4", now = 70)
    check("#2 and counts the waiters ahead by owner", line is not None and "ubuntu/workspace_81 x4" in line
          and "ubuntu/workspace_6 x1" in line, str(line))
    check("#2 queue_position follows the lane order", q.queue_position(sweep, "other") == 1)



def test_scan_1209_fixes() -> None:
    print("\nscan 1209: per-runner failure tally flags only outliers; a patch that misses its base is refused early")
    q = _load(ROOT / "push_queue.py")
    check("#1 ephemeral runner names key on host / host-device",
          q.runner_key("ephemeral-devlab-x2-la03-s05-d02-148618592470") == "la03-s05"
          and q.runner_key("ephemeral-devlab-x2-la03-s05-d02-148618592470", "device") == "la03-s05-d02"
          and q.runner_key("my-box") == "my-box")
    win, lin = ["self-hosted", "Windows", "strix-halo", "devlab-dispatch"], ["self-hosted", "Linux", "strix-halo"]

    def jobs(host, os_labels, ok, bad, cancelled = 0):
        out = [{"run_id": i, "runner_name": f"ephemeral-devlab-x2-{host}-d01-14800000{i:04d}", "labels": os_labels,
                "conclusion": "success"} for i in range(ok)]
        out += [{"run_id": 900 + i, "runner_name": f"ephemeral-devlab-x2-{host}-d02-14800001{i:04d}",
                 "labels": os_labels, "conclusion": "failure"} for i in range(bad)]
        out += [{"run_id": 950, "runner_name": "", "labels": os_labels, "conclusion": "cancelled"}] * cancelled
        return out

    # 2026-12-09 shape: two Windows hosts both failing ~70% (harness, not runner); Linux hosts green
    seen = jobs("la03-s02", win, 4, 11) + jobs("la03-s05", win, 9, 17, cancelled = 3) + jobs("la03-s01", lin, 15, 0)
    tal = q.runner_tally(seen)
    check("#1 tally counts verdicts only, per OS and host",
          tal[("windows", "la03-s05")]["total"] == 26 and tal[("windows", "la03-s05")]["failed"] == 17
          and tal[("linux", "la03-s01")]["failed"] == 0, str(tal)[:300])
    check("#1 a pool-wide failure rate flags nobody", q.flag_runners(tal) == [], str(q.flag_runners(tal)))
    bad = jobs("la03-s01", win, 8, 2) + jobs("la03-s02", win, 9, 1) + jobs("la03-s03", win, 7, 2) \
        + jobs("la03-s05", win, 2, 10) + jobs("la03-s04", lin, 1, 9)
    fl = q.flag_runners(q.runner_tally(bad))
    check("#1 a host far above its same-OS peers is flagged; Linux is not judged against Windows",
          [(f["os"], f["runner"]) for f in fl] == [("windows", "la03-s05")] and fl[0]["peer_median"] == 0.2, str(fl))
    check("#1 a lone host (no peers) and a thin sample are never flagged",
          q.flag_runners(q.runner_tally(jobs("x-s1", win, 0, 9))) == []
          and q.flag_runners(q.runner_tally(jobs("a-s1", win, 1, 3) + jobs("a-s2", win, 9, 0)
                                            + jobs("a-s3", win, 9, 0))) == [])
    msg = q.admin_action(fl[0])
    check("#1 the flag names the admin action and why the workflow cannot do it",
          "la03-s05" in msg and "runs-on" in msg and "drain host" in msg and "strix-halo" in msg, msg)
    with tempfile.TemporaryDirectory() as td:
        f = Path(td) / "jobs.json"
        f.write_text(json.dumps({"jobs": bad}), encoding = "utf-8")
        r = subprocess.run([sys.executable, str(ROOT / "push_queue.py"), "runners", "--jobs-json", str(f)],
                           capture_output = True, text = True, env = dict(os.environ, AMD_CI_QUEUE_DIR = td))
        check("#1 `runners --jobs-json` tallies offline, exits 1 on a flag and caches nothing",
              r.returncode == 1 and "FLAGGED la03-s05" in r.stdout and not (Path(td) / "runners.json").exists(),
              r.stdout[-400:] + r.stderr[-300:])
        (Path(td) / "runners.json").write_text(json.dumps(q.runner_report(bad)), encoding = "utf-8")
        r = subprocess.run([sys.executable, str(ROOT / "push_queue.py"), "status"], capture_output = True, text = True,
                           env = dict(os.environ, AMD_CI_QUEUE_DIR = td))
        check("#1 status shows the cached flag (no network)", "RUNNER FLAGGED" in r.stdout and "la03-s05" in r.stdout,
              r.stdout[-400:] + r.stderr[-300:])

        sc = _load(ROOT / "scaffold.py")
        def g(d, *a):
            return subprocess.run(["git", "-c", "user.email=t@t", "-c", "user.name=t", *a], cwd = d,
                                  capture_output = True, text = True, check = True).stdout.strip()

        up = Path(td) / "up"
        up.mkdir()
        g(up, "init", "-q", "-b", "main")
        (up / "f").write_text("a\n", encoding = "utf-8")
        g(up, "add", "f")
        g(up, "commit", "-q", "-m", "c")
        sha = g(up, "rev-parse", "HEAD")
        good, miss = Path(td) / "fix.diff", Path(td) / "miss.diff"
        good.write_text("--- a/f\n+++ b/f\n@@ -1 +1 @@\n-a\n+b\n", encoding = "utf-8")
        miss.write_text("--- a/g\n+++ b/g\n@@ -1 +1 @@\n-a\n+b\n", encoding = "utf-8")
        before = g(up, "status", "--porcelain")
        check("#2 a patch that applies at its base passes", sc.patch_applies_locally(good, sha, [up])[0] == "ok")
        st, det = sc.patch_applies_locally(miss, sha, [up])
        check("#2 a patch made against another base fails (Resolve states, run 48351450713)",
              st == "fail" and "g" in det, det)
        check("#2 an unknown base is a skip, not a verdict",
              sc.patch_applies_locally(good, "b" * 40, [up])[0] == "skip"
              and sc.patch_applies_locally(good, sha, [Path(td) / "nope"])[0] == "skip")
        check("#2 the check leaves the clone untouched", g(up, "status", "--porcelain") == before
              and (up / "f").read_text(encoding = "utf-8") == "a\n")
        r = subprocess.run([sys.executable, str(ROOT / "scaffold.py"), "--pr", "1", "--no-suites", "--out",
                            str(Path(td) / "o"), "--patch", str(miss), "--patch-base", sha],
                           capture_output = True, text = True, env = dict(os.environ, AMD_CI_PATCH_CHECK_REPO = str(up)))
        check("#2 scaffold refuses it before writing the branch",
              r.returncode != 0 and "does not apply" in r.stderr and not (Path(td) / "o").exists(), r.stderr[-300:])


def test_scan_1210_fixes() -> None:
    print("\nscan 1210: long exclusive tickets need --long and yield the lane to short ones")
    import io
    from contextlib import redirect_stderr, redirect_stdout
    from types import SimpleNamespace
    q = _load(ROOT / "push_queue.py")
    def T(i, ws, created, long = False, state = "waiting", pushed_at = None):
        return dict({"id": i, "mode": "exclusive", "state": state, "os": "linux", "created": created, "long": long,
                     "dir": f"/mnt/disks/x/ubuntu/workspace_{ws}/ci", "user": "ubuntu", "branch": f"b-{i}"},
                    **({"pushed_at": pushed_at} if pushed_at else {}))
    now = 10_000.0
    lane = [T("sweep", 33, now - 600, long = True), T("short", 81, now - 60)]
    got = [t["id"] for t in q.exclusive_order(lane, q.GPU_GROUP, now = now)]
    check("#1 a short ticket goes before an older --long one", got == ["short", "sweep"], str(got))
    got = [t["id"] for t in q.exclusive_order(lane, q.GPU_GROUP, now = now - 600 + q.LONG_DEFER_S + 1)]
    check("#1 a --long ticket goes first once it has waited LONG_DEFER_S", got == ["sweep", "short"], str(got))
    with tempfile.TemporaryDirectory() as td:
        d = Path(td) / "custom"
        wf = d / ".github" / "workflows"
        wf.mkdir(parents = True)
        (wf / "x.yml").write_text(
            "on: push\njobs:\n  prep:\n    runs-on: [self-hosted, linux]\n    timeout-minutes: 30\n"
            "  gpu:\n    runs-on: [self-hosted, linux, gfx1151]\n    timeout-minutes: 300\n"
            "    concurrency:\n      group: amd-ci-gfx1151-gpu\n      cancel-in-progress: false\n"
            "    strategy:\n      matrix:\n        leg: [a, b]\n", encoding = "utf-8")
        check("#1 lane bound = GPU-group jobs' timeout x legs (prep job not counted)", q.gpu_lane_minutes(d) == 600,
              str(q.gpu_lane_minutes(d)))
        (wf / "x.yml").write_text("on: push\nconcurrency:\n  group: amd-ci-gfx1151-gpu\njobs:\n"
                                  "  a:\n    runs-on: [self-hosted]\n  b:\n    runs-on: [self-hosted]\n    timeout-minutes: 20\n",
                                  encoding = "utf-8")
        check("#1 a workflow-level group counts every job, unset timeout = 360", q.gpu_lane_minutes(d) == 380,
              str(q.gpu_lane_minutes(d)))
    with tempfile.TemporaryDirectory() as td:
        old_env = os.environ.get("AMD_CI_QUEUE_DIR")
        os.environ["AMD_CI_QUEUE_DIR"] = str(Path(td) / "q")
        real = (q.tick, q.spawn_driver)
        try:
            q.tick = lambda *a, **k: None
            q.spawn_driver = lambda tid, ms = None: None
            d = Path(td) / "ci"
            _ci_dir(d)
            (d / ".github" / "workflows" / "b.yml").write_text(
                "on: push\njobs:\n  gpu:\n    timeout-minutes: 300\n    concurrency:\n      group: amd-ci-gfx1151-gpu\n"
                "    steps:\n      - run: python3 amd_ci/probes/p.py\n", encoding = "utf-8")
            def sub(branch, **kw):
                err = io.StringIO()
                with redirect_stdout(io.StringIO()), redirect_stderr(err):
                    rc = q.cmd_submit(SimpleNamespace(dir = str(d), branch = branch, remote = q.REMOTE, no_wait = True,
                                                      wait = False, max_shared = None, pack = False, **kw))
                with q.locked_state() as st:
                    t = next((x for x in st["tickets"] if x["branch"] == branch), None)
                return rc, t, err.getvalue()
            rc, t, err = sub("amd-ci-long")
            check("#1 a 300 min hand-written exclusive branch is refused without --long",
                  rc == 2 and t is None and "--long" in err and "300 min" in err, f"rc={rc} {err[-200:]}")
            rc, t, _ = sub("amd-ci-long2", long = True)
            check("#1 with --long it is queued, marked long, est 300", rc == 0 and t and t["long"] and t["est_min"] == 300,
                  str(t)[:200])
            rc, t, _ = sub("amd-ci-short", est_min = 40)
            check("#1 a real --est-min under the cap is queued as short", rc == 0 and t and not t["long"], str(t)[:200])
            (d / "amd_ci_batch.json").write_text("{}", encoding = "utf-8")
            rc, t, _ = sub("amd-ci-scaffolded")
            check("#1 a scaffold.py branch is not judged on its timeout ceiling", rc == 0 and t and "long" not in t,
                  str(t)[:200])
        finally:
            q.tick, q.spawn_driver = real
            if old_env is None:
                os.environ.pop("AMD_CI_QUEUE_DIR", None)
            else:
                os.environ["AMD_CI_QUEUE_DIR"] = old_env
    dsrc = (ROOT.parent / "diffusion_bench" / "amd" / "scaffold_diffusion.py").read_text(encoding = "utf-8")
    check("#1 diffusion parts submit with their planned --est-min", '--est-min {max(1, round(m[' in dsrc)


def test_scan_1211_fixes() -> None:
    print("\nscan 1211: unreachable heads hold their lane, measured GPU holds, workflow edits re-admitted in place")
    import io
    from contextlib import redirect_stderr, redirect_stdout
    from types import SimpleNamespace
    start = len(FAILURES)
    q = _load(ROOT / "push_queue.py")

    def T(i, ws, created, mode = "exclusive", long = False, os_ = "linux", **kw):
        return dict({"id": i, "mode": mode, "state": "waiting", "os": os_, "created": created, "long": long,
                     "dir": f"/mnt/disks/x/ubuntu/workspace_{ws}/ci_{i}", "user": "ubuntu", "branch": f"b-{i}"}, **kw)
    # #1 the 12-11 case: ws81's short ticket heads the lane; a daniel3 tick cannot read ubuntu's home.
    now = 50_000.0
    lane = [T("klein", 81, now - 1800), T("lrocm", 33, now - 300, long = True), T("lvk", 33, now - 200, long = True),
            T("sh", 81, now - 100, mode = "shared")]
    lane[1]["dir"] = lane[2]["dir"] = "/mnt/disks/x/daniel3/workspace_33/ci"
    pushed = []

    def fake(t):
        if t["dir"].startswith("/mnt/disks/x/ubuntu/"):
            raise q.NotMine(t["dir"])
        pushed.append(t["id"])
        t["state"], t["pushed_at"] = "pushed", time.time()
        return True
    with redirect_stdout(io.StringIO()):
        q.dispatch(lane, push_fn = fake)
    check("#1 a tick that cannot reach the lane head pushes no --long ticket past it", pushed == [], str(pushed))
    check("#1 the head stays waiting, unfailed, with its first miss recorded",
          lane[0]["state"] == "waiting" and "push_failures" not in lane[0] and lane[0].get("unreachable_since"))
    check("#1 the long tickets keep waiting", lane[1]["state"] == lane[2]["state"] == "waiting")
    fail: set = set()
    check("#1 an unreachable SHARED ticket holds nothing", q.hold_lane(lane[3], lane, fail, now) is False and not fail)
    check("#1 the Windows lane is not held by a Linux head",
          q.hold_lane(lane[0], lane + [T("win", 6, now, os_ = "windows", group = q.WINDOWS_GPU_GROUP)], fail,
                      lane[0]["unreachable_since"]) and "win" not in fail and {"klein", "lrocm", "lvk"} <= fail, str(fail))
    lane[0]["unreachable_since"] = time.time() - q.NOTMINE_HOLD_S - 1
    with redirect_stdout(io.StringIO()):
        q.dispatch(lane, push_fn = fake)
    check("#1 past the hold (owner's driver gone) the next waiter goes", pushed == ["lrocm"], str(pushed))
    own = T("o", 81, 1.0, unreachable_since = 5.0)
    with tempfile.TemporaryDirectory() as td:
        with _GitIdentity():
            remote = Path(td) / "r.git"
            subprocess.run(["git", "init", "-q", "--bare", str(remote)], check = True)
            d = Path(td) / "ci"
            _ci_dir(d)
            own.update(dir = str(d), remote = str(remote), user = None, mode = "shared")
            with redirect_stdout(io.StringIO()):
                ok = q.push(own)
        check("#1 the owner's push clears the miss marker", ok is True and "unreachable_since" not in own, str(own))

    # #3 hold ledger
    jobs = [{"name": "GPU", "startedAt": "2026-12-11T10:00:00Z", "completedAt": "2026-12-11T10:42:00Z"},
            {"name": "GPU 2", "startedAt": "2026-12-11T10:43:00Z", "completedAt": "2026-12-11T11:00:30Z"}]
    check("#3 hold = first GPU job start to last GPU job end", abs((q.gpu_hold_minutes(jobs) or 0) - 60.5) < 1e-6,
          str(q.gpu_hold_minutes(jobs)))
    check("#3 no timestamps, no hold", q.gpu_hold_minutes([{"name": "GPU"}]) is None)
    tk = T("m", 33, 1.0, state = "running", gpu_jobs = ["GPU", "GPU 2"], wf_key = "amd_ci")
    q.apply_run(tk, {"databaseId": 9, "status": "completed", "conclusion": "success"}, None, jobs)
    check("#3 a finished exclusive run carries its measured hold", tk["state"] == "done" and tk.get("hold_min") == 60.5, str(tk))
    tc = T("c", 33, 1.0, state = "running", gpu_jobs = ["GPU", "GPU 2"], wf_key = "amd_ci")
    q.apply_run(tc, {"databaseId": 9, "status": "completed", "conclusion": "cancelled"}, None, jobs)
    check("#3 a cancelled run is not measured", "hold_min" not in tc, str(tc))
    st: dict = {}
    q.record_holds(st, [tk, tc], now = 100.0)
    q.record_holds(st, [tk], now = 200.0)
    key = q.hold_key(tk)
    check("#3 recorded once per ticket under (owner, branch family, OS) (scan 1212)",
          key.endswith("|b-m|linux") and "/" not in key.split("|")[0] and
          st["holds"] == {key: [{"min": 60.5, "t": 100}]} and tk["hold_recorded"], str(st))
    pk = dict(tk, id = "p", members = ["a", "b"], hold_recorded = False)
    q.record_holds(st, [pk])
    check("#3 a pack's hold is not one owner's", len(st["holds"][key]) == 1)
    for i in range(30):
        q.record_holds(st, [dict(tk, id = f"k{i}", hold_recorded = False, hold_min = 20)])
    check("#3 the ledger keeps the last HOLD_KEEP runs", len(st["holds"][key]) == q.HOLD_KEEP)
    check("#3 an estimate within 2x of the median is not warned", q.est_warning(st, key, 30) is None)
    w = q.est_warning(st, key, 150)
    check("#3 --est-min 150 against a 20 min median warns", bool(w) and "150" in w and "20 min" in w, str(w))
    check("#3 so does a far too short one", bool(q.est_warning(st, key, 5)))
    check("#3 fewer than HOLD_MIN_SAMPLES runs: no warning", q.est_warning({"holds": {key: [{"min": 20}]}}, key, 300) is None)
    check("#3 no estimate: no warning", q.est_warning(st, key, None) is None)
    with tempfile.TemporaryDirectory() as td:
        old_env = os.environ.get("AMD_CI_QUEUE_DIR")
        os.environ["AMD_CI_QUEUE_DIR"] = str(Path(td) / "q")
        real = (q.tick, q.spawn_driver)
        try:
            q.tick = lambda *a, **k: None
            q.spawn_driver = lambda tid, ms = None: None
            d = Path(td) / "ubuntu" / "workspace_7" / "ci"
            _ci_dir(d)
            (d / ".github" / "workflows" / "b.yml").write_text(
                "on: push\njobs:\n  gpu:\n    timeout-minutes: 300\n    concurrency:\n      group: amd-ci-gfx1151-gpu\n"
                "    steps:\n      - run: python3 amd_ci/probes/p.py\n", encoding = "utf-8")
            with q.locked_state() as s:
                import getpass   # noqa: PLC0415
                s["holds"] = {q.hold_key({"dir": str(d.resolve()), "user": getpass.getuser(), "branch": "x-3"}):
                              [{"min": 10}, {"min": 12}, {"min": 14}]}
            err = io.StringIO()
            with redirect_stdout(io.StringIO()), redirect_stderr(err):
                rc = q.cmd_submit(SimpleNamespace(dir = str(d), branch = "x", remote = q.REMOTE, no_wait = True,
                                                  wait = False, max_shared = None, pack = False, est_min = 150))
            with q.locked_state() as s:
                t = next((x for x in s["tickets"] if x["branch"] == "x"), None)
            check("#3 submit warns on --est-min 150 vs a 12 min median but still queues it",
                  rc == 0 and t is not None and "WARNING" in err.getvalue() and "12 min" in err.getvalue()
                  and t["wf_key"] == "b" and t["est_src"] == "flag", f"rc={rc} {err.getvalue()[-300:]}")
        finally:
            q.tick, q.spawn_driver = real
            if old_env is None:
                os.environ.pop("AMD_CI_QUEUE_DIR", None)
            else:
                os.environ["AMD_CI_QUEUE_DIR"] = old_env

    # #4 workflow edited after submit: re-admitted in place
    grouped = ("on: push\njobs:\n  gpu:\n    runs-on: [self-hosted, linux]\n    timeout-minutes: 30\n"
               "    concurrency:\n      group: amd-ci-gfx1151-gpu\n    steps:\n      - run: python3 amd_ci/probes/p.py\n")
    with _GitIdentity(), tempfile.TemporaryDirectory() as td:
        td = Path(td)
        remote = td / "r.git"
        subprocess.run(["git", "init", "-q", "--bare", str(remote)], check = True)
        d = td / "w"
        _ci_dir(d)
        tk = {"id": "x", "dir": str(d), "branch": "b", "remote": str(remote), "mode": "shared", "os": "linux",
              "state": "waiting", "created": 7.0, "workflow_digest": q.dir_workflow_digest(d)}
        (d / ".github" / "workflows" / "b.yml").write_text(grouped, encoding = "utf-8")
        with redirect_stdout(io.StringIO()):
            ok = q.push(tk)
        check("#4 an edit that moves it to the exclusive lane is re-queued there, keeping its age, not pushed",
              ok is False and tk["state"] == "waiting" and tk["mode"] == "exclusive" and tk["group"] == q.GPU_GROUP
              and tk["created"] == 7.0 and "push_failures" not in tk and not _remote_files(remote), str(tk))
        with redirect_stdout(io.StringIO()):
            ok = q.push(tk)
        check("#4 its next turn pushes the edited workflow", ok is True and tk["state"] == "pushed"
              and "concurrency" in _remote_files(remote)[".github/workflows/b.yml"], str(tk))
        (d / ".github" / "workflows" / "b.yml").write_text(grouped.replace(
            "    steps:", "    strategy: {matrix: {a: [1, 2]}}\n    steps:"), encoding = "utf-8")
        tk.update(state = "waiting")
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            ok = q.push(tk)
        check("#4 an edit submit would refuse (a grouped matrix) is still refused",
              ok is False and tk["conclusion"] == "push_refused" and "would not be admitted" in tk["last_error"]
              and "matrix" in tk["last_error"], str(tk))
        (d / ".github" / "workflows" / "b.yml").write_text(grouped.replace("timeout-minutes: 30", "timeout-minutes: 300"),
                                                          encoding = "utf-8")
        tk.update(state = "waiting", est_src = "timeout", est_min = 30.0, long = False, long_ok = False)
        tk.pop("conclusion", None)
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            ok = q.push(tk)
        check("#4 an edit that turns a short hand-written ticket long without --long is refused",
              ok is False and "AMD_CI_QUEUE_EXCLUSIVE_LONG_MIN" in tk.get("last_error", ""), str(tk))
    assert len(FAILURES) == start, FAILURES[start:]   # a failed check fails this test under pytest too


def test_scan_1212_fixes() -> None:
    print("\nscan 1212: long tickets skip the pending slot, family hold ledger, install timing, wider packing")
    q = _load(ROOT / "push_queue.py")
    now = time.time()

    def T(i, ws, created, state = "waiting", **kw):
        return dict({"id": i, "mode": "exclusive", "state": state, "os": "linux", "created": created,
                     "dir": f"/mnt/disks/x/u/workspace_{ws}/ci", "user": "u", "branch": f"amd-ci-{i}"}, **kw)

    # #1 a long ticket is never parked in GitHub's single pending slot while another run holds the GPU
    run = T("lrocm", 33, now - 9000, "running", long = True, est_min = 240, pushed_at = now - 8000)
    lvk = T("lvk", 33, now - 3000, long = True, est_min = 240)
    check("#1 GPU busy, only a long ticket waiting: nothing is pushed", q.plan([run, lvk]) == [], str(q.plan([run, lvk])))
    short = T("am18", 6, now - 60, est_min = 5)
    check("#1 a short ticket arriving meanwhile takes the pending slot", q.plan([run, lvk, short]) == ["am18"])
    est_only = T("est", 33, now - 3000, est_min = q.PENDING_MAX_MIN + 1)
    check("#1 an estimate over the pending cap counts as long even without --long", q.pending_long(est_only)
          and q.plan([run, est_only]) == [])
    check("#1 GPU free: the long ticket is pushed", q.plan([dict(run, state = "done"), lvk]) == ["lvk"])
    done_gpu = dict(run, gpu_done = True)
    check("#1 a running ticket whose GPU jobs all finished leaves the lane free", q.plan([done_gpu, lvk]) == ["lvk"])
    old = T("lvk", 33, now - q.LONG_DEFER_S - 60, long = True, est_min = 240)
    check("#1 a long head past LONG_DEFER is not passed over again: the slot stays empty while the GPU is busy",
          q.plan([run, old, T("s33", 33, now - 60, est_min = 5)]) == [], str(q.plan([run, old, T("s33", 33, now - 60)])))
    check("#1 ... and goes as soon as the GPU frees", q.plan([dict(run, state = "done"), old, T("s33", 33, now - 60)]) == ["lvk"])
    a1, b1 = T("a1", 33, now - 500, est_min = 10), T("b1", 6, now - 400, est_min = 10)
    got = q.plan([run, lvk, a1, b1])
    check("#1 cross-owner round robin still decides among the short ones (#1254)", got == ["b1"], str(got))
    tk = T("g", 1, 1.0, "pushed", gpu_jobs = ["GPU"])
    q.apply_run(tk, {"databaseId": 1, "status": "in_progress"}, None,
                [{"name": "GPU", "status": "completed", "conclusion": "success", "steps": [{"conclusion": "success"}]}])
    check("#1 apply_run marks gpu_done once the GPU job completed while the run goes on",
          tk["state"] == "running" and tk.get("gpu_done") is True, str(tk))
    line = q.lane_line([run, lvk], "lvk", now)
    check("#1 lane_line says a long ticket waits for a free GPU", bool(line) and "never parked in the pending slot" in line, str(line))

    # #2 hold ledger keyed by owner + branch family + OS, owner ratio fallback
    fam = {b: q.hold_family(b) for b in ("amd-ci-r10-lrocm", "amd-ci-r10-lrocm-rc", "amd-ci-r11-lrocm-v2",
                                         "amd-ci-pr22954-mem", "amd-ci-pr23001-mem", "amd-ci-20261212-153000-x")}
    check("#2 PR numbers, rounds, timestamps and -rc / -vN fold into one family",
          fam["amd-ci-r10-lrocm"] == fam["amd-ci-r10-lrocm-rc"] == fam["amd-ci-r11-lrocm-v2"] == "r-lrocm"
          and fam["amd-ci-pr22954-mem"] == fam["amd-ci-pr23001-mem"] and fam["amd-ci-20261212-153000-x"] == "x", str(fam))
    check("#2 the OS splits a family", q.hold_key(T("r10-wvk", 33, 0, os = "windows")) != q.hold_key(T("r10-wvk", 33, 0)))
    st: dict = {"tickets": []}
    for i, (b, est, held) in enumerate([("r10-lrocm", 240, 117), ("r10-lrocm-rc", 180, 74), ("r10-lvk", 240, 96)]):
        t = T(b, 33, 1.0, "done", hold_min = held, est_min = est)
        t["id"] = f"h{i}"
        q.record_holds(st, [t], now = 100.0 + i)
    k = q.hold_key(T("r11-lrocm", 33, 0))
    check("#2 reruns of one family share a history", len(st["holds"].get(k, [])) == 2
          and all("est" in x for x in st["holds"][k]), str(st["holds"]))
    w = q.est_warning(st, q.hold_key(T("r12-newthing", 33, 0)), 240)
    check("#2 no family history: the owner's own median hold/estimate ratio (41%) warns", bool(w) and "41%" in w
          and "~99 min" in w, str(w))
    check("#2 an estimate the owner's ratio supports is not warned",
          q.est_warning({"tickets": [], "holds": {k: [{"min": 100, "est": 120}] * 3}}, q.hold_key(T("new", 33, 0)), 120) is None)
    check("#2 another owner's ratio is not used", q.est_warning(st, q.hold_key(T("x", 81, 0, user = "v")), 240) is None)
    tix = {"tickets": [dict(T(f"t{i}", 81, 0, "done"), hold_min = 20, est_min = 100) for i in range(3)], "holds": {}}
    check("#2 finished tickets not yet in the ledger count for the ratio", bool(q.est_warning(tix, q.hold_key(T("y", 81, 0)), 100)))

    # #3 install phase timing and the cache off the standard path
    pt = _load(ROOT / "lib" / "phase_time.py")
    lines = pt.summarize([(0.1, "start"), (0.2, "Resolved 120 packages in 1.10s"), (20.0, "Installed 120 packages in 3.4s"),
                          (21.0, "done")], 30.0, "install.sh", 0)
    check("#3 phase summary: total, uv's own timings, slowest stretch first",
          lines[0].startswith("phase: install.sh total 30.0 s (exit 0") and any("tool: Resolved 120" in x for x in lines)
          and "19.8 s after +0.2 s: Resolved" in next((x for x in lines if "slowest" in x), ""), "\n".join(lines))
    with tempfile.TemporaryDirectory() as td:
        log = Path(td) / "install.log"
        r = subprocess.run([sys.executable, str(ROOT / "lib" / "phase_time.py"), "--log", str(log), "--label", "x", "--",
                            sys.executable, "-c", "print('Installed 3 packages in 1.0s'); import sys; sys.exit(3)"],
                           capture_output = True, text = True)
        check("#3 phase_time keeps the command's exit code and its output in the log, stamped",
              r.returncode == 3 and "phase: x total" in r.stdout and "[+" in log.read_text(encoding = "utf-8")
              and "Installed 3 packages" in log.read_text(encoding = "utf-8"), r.stdout + r.stderr)
    tpl = (ROOT / "templates" / "workflow.yml").read_text(encoding = "utf-8")
    check("#3 both install.sh steps run under phase_time.py", tpl.count("lib/phase_time.py\" --log \"$AMD_CI_WORK/out/install.log\"") == 2
          and tpl.count("bash install.sh --local") == 2)
    hc = _load(ROOT / "lib" / "host_cache.py")
    check("#3 an unpinned spec with an unchanged --lock keeps its venv across days (no daily re-resolve)",
          hc.venv_key("py", "i", "", "torch", "L", "2026-12-12") == hc.venv_key("py", "i", "", "torch", "L", "2026-12-13")
          and hc.venv_key("py", "i", "", "torch", "", "2026-12-12") != hc.venv_key("py", "i", "", "torch", "", "2026-12-13")
          and hc.venv_key("py", "i", "", "torch", "L", "d") != hc.venv_key("py", "i", "", "torch", "M", "d"))

    # #4 packing: why not, repo-local probes, Windows stays out
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        hand = td / "hand"
        _ci_dir(hand)
        check("#4 a hand-written workflow says why it is not packable",
              any("hand-written" in x for x in q.pack_blockers(hand, None, "exclusive")))
        check("#4 --no-pack says so", q.pack_blockers(hand, {}, "exclusive", want_pack = False) == ["submitted with --no-pack"])
        check("#4 a shared ticket says so", "shared" in q.pack_blockers(hand, {}, "shared")[0])
        win = q.pack_blockers(hand, {"os": "windows", "targets": [{}]}, "exclusive")
        check("#4 Windows is still not packable, with the reason", len(win) == 1 and win[0].startswith("Windows"), str(win))
        members = []
        for k, pr in enumerate((41, 42), 1):
            out = td / f"c{k}"
            ov = td / f"ov{k}"
            (ov / "probes").mkdir(parents = True)
            (ov / "probes" / f"own{k}_probe.py").write_text("print('x')\n", encoding = "utf-8")
            (ov / "probes" / "shared_helper.py").write_text("H = 1\n", encoding = "utf-8")
            (ov / "criteria").mkdir()
            (ov / "criteria" / f"own{k}.py").write_text("MODE = 'differential'\n", encoding = "utf-8")
            r = _scaffold(["--pr", str(pr), "--probe", f"amd_ci/probes/own{k}_probe.py", "--criteria",
                           f"amd_ci/criteria/own{k}.py", "--no-suites", "--out", str(out), "--branch", f"c{k}",
                           "--overlay", str(ov)])
            spec = json.loads((out / "amd_ci_batch.json").read_text(encoding = "utf-8")) if r.returncode == 0 else {}
            members.append({"id": f"c{k}", "dir": str(out), "branch": f"c{k}", "os": "linux", "created": k, "spec": spec,
                            "user": "u", "group": "amd-ci-gfx1151-gpu"})
        check("#4 scaffold marks a repo-local probe branch packable", all(m["spec"].get("packable") for m in members),
              str([m["spec"].get("packable") for m in members]))
        check("#4 submit finds nothing blocking it", q.pack_blockers(Path(members[0]["dir"]), members[0]["spec"], "exclusive") == [],
              str(q.pack_blockers(Path(members[0]["dir"]), members[0]["spec"], "exclusive")))
        check("#4 its extra files are the repo-local ones", sorted(q.member_extras(Path(members[0]["dir"]), members[0]["spec"]))
              == ["criteria/own1.py", "probes/own1_probe.py", "probes/shared_helper.py"])
        check("#4 it regenerates exactly with its own files carried along", all(q.regenerates_exactly(m) for m in members))
        pack = q.make_pack(members)
        pdir = Path(pack["dir"]) if pack else td / "none"
        check("#4 the pack carries every member's repo-local files and passes check_dir",
              pack is not None and all((pdir / "amd_ci" / f).is_file() for f in
                                       ("probes/own1_probe.py", "probes/own2_probe.py", "criteria/own1.py", "criteria/own2.py"))
              and q.check_dir(pdir) is None, str(pack)[:300])
        (Path(members[0]["dir"]) / "amd_ci" / "probes" / "own1_probe.py").write_text("print('edited')\n", encoding = "utf-8")
        check("#4 a repo-local file edited after scaffolding is the user's payload: carried as it is",
              q.regenerates_exactly(members[0]))
        (Path(members[1]["dir"]) / "amd_ci" / "probes" / "shared_helper.py").write_text("H = 2\n", encoding = "utf-8")
        import io
        from contextlib import redirect_stdout
        buf = io.StringIO()
        with redirect_stdout(buf):
            clash = q.make_pack(members)
        check("#4 two members with different bytes at one path are not packed together",
              clash is None and "shared_helper.py differs" in buf.getvalue(), buf.getvalue())
        edited = Path(members[0]["dir"]) / "amd_ci" / "lib" / "gate.py"
        edited.write_text(edited.read_text(encoding = "utf-8") + "\n# local edit\n", encoding = "utf-8")
        bl = q.pack_blockers(Path(members[0]["dir"]), members[0]["spec"], "exclusive")
        check("#4 an edited toolkit file is named as the blocker", any("amd_ci/lib/gate.py" in x for x in bl), str(bl))
        check("#4 and it does not regenerate exactly", not q.regenerates_exactly(members[0]))


def test_scan_1212_windows_leg() -> None:
    print("\nscan 1212 #6: a Windows-relevant PR gets the Windows 11 leg on its own; --linux-only opts out")
    sc = _load(ROOT / "scaffold.py")
    q = _load(ROOT / "push_queue.py")
    check("#6 a .ps1 path is Windows evidence", bool(sc.windows_evidence(["install.ps1"], "", "")))
    check("#6 os.name == 'nt' in the diff is Windows evidence",
          bool(sc.windows_evidence(["unsloth/x.py"], "diff --git a/unsloth/x.py b/unsloth/x.py\n@@ -1 +1 @@\n"
                                   "+if os.name == \"nt\":\n", "")))
    check("#6 a Windows title is Windows evidence", bool(sc.windows_evidence([], "", "Fix Studio launch on Windows")))
    check("#6 a plain change is not", sc.windows_evidence(["unsloth/models/llama.py"],
                                                          "diff --git a/unsloth/models/llama.py b/unsloth/models/llama.py\n"
                                                          "@@ -1 +1 @@\n+x = 1\n", "Speed up RoPE") == [])
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        info = td / "info.json"
        info.write_text(json.dumps({
            "5": {"files": ["studio/install.ps1"], "diff": "", "title": "studio: fix installer"},
            "6": {"files": ["unsloth/models/llama.py"], "diff": "", "title": "Speed up RoPE"},
            "7": {"files": ["unsloth_zoo/utils.py"], "diff": "diff --git a/unsloth_zoo/utils.py b/unsloth_zoo/utils.py\n"
                  "@@ -1 +1 @@\n+    if sys.platform == \"win32\":\n", "title": "zoo: path fix"}}), encoding = "utf-8")
        env = {**os.environ, "AMD_CI_SCAFFOLD_DETECT": "1", "AMD_CI_SCAFFOLD_PR_INFO": str(info)}

        def scaf(*argv):
            return subprocess.run([sys.executable, str(ROOT / "scaffold.py"), *argv], capture_output = True, text = True,
                                  env = env)
        r = scaf("--pr", "5", "--out", str(td / "a"), "--branch", "amd-ci-pr5")
        win = td / "a_win" / ".github" / "workflows" / "amd-ci-pr5-win.yml"
        wtext = win.read_text(encoding = "utf-8") if win.is_file() else ""
        check("#6 a Windows-relevant PR also gets <out>_win / <branch>-win, a Windows Studio branch",
              r.returncode == 0 and "Windows, strix-halo" in wtext and "install.ps1" in wtext
              and (td / "a" / ".github" / "workflows" / "amd-ci-pr5.yml").is_file(), (r.stdout + r.stderr)[-600:])
        last = [x for x in r.stdout.splitlines() if x.startswith("OS legs")]
        check("#6 the summary names both legs", bool(last) and "Linux ROCm: " + str(td / "a") in last[-1]
              and "Windows 11: " + str(td / "a_win") in last[-1] and "auto: Windows-relevant" in last[-1], str(last))
        check("#6 the Windows leg's manifest is a Windows one and Linux's is not touched by the detection",
              json.loads((td / "a_win" / "amd_ci_batch.json").read_text(encoding = "utf-8"))["os"] == "windows"
              and "--linux-only" not in (td / "a" / "amd_ci_batch.json").read_text(encoding = "utf-8"))
        r = scaf("--pr", "5", "--out", str(td / "b"), "--branch", "amd-ci-pr5b", "--linux-only")
        check("#6 --linux-only opts out, and the summary says the Windows leg is not scaffolded",
              r.returncode == 0 and not (td / "b_win").exists()
              and any(x.startswith("OS legs") and "Windows 11: not scaffolded (--linux-only)" in x for x in r.stdout.splitlines()),
              (r.stdout + r.stderr)[-400:])
        check("#6 --linux-only leaves the manifest identical (packing regenerates it)",
              (td / "a" / "amd_ci_batch.json").read_text(encoding = "utf-8").replace("amd-ci-pr5\"", "X\"")
              == (td / "b" / "amd_ci_batch.json").read_text(encoding = "utf-8").replace("amd-ci-pr5b\"", "X\""))
        r = scaf("--pr", "6", "--out", str(td / "c"), "--branch", "amd-ci-pr6")
        check("#6 any other PR: no Windows branch, but one line names the Windows leg as available",
              r.returncode == 0 and not (td / "c_win").exists() and "Windows 11 leg available" in r.stdout
              and "--windows" in r.stdout, (r.stdout + r.stderr)[-400:])
        r = scaf("--pr", "7", "--repo", "unslothai/unsloth-zoo", "--out", str(td / "z"), "--branch", "amd-ci-z7")
        zt = "".join(p.read_text(encoding = "utf-8") for p in (td / "z_win" / ".github" / "workflows").glob("*.yml")) \
            if (td / "z_win").is_dir() else ""
        check("#6 an unsloth-zoo PR's Windows leg gets ROCm torch (the zoo has no install.ps1)",
              r.returncode == 0 and ("whl-multi-arch" in zt or "torch torchvision" in zt), (r.stdout + r.stderr)[-500:])
        r = scaf("--pr", "5", "--out", str(td / "w"), "--branch", "amd-ci-pr5w", "--windows")
        check("#6 a --windows scaffold says the Linux leg is not in this branch",
              r.returncode == 0 and any(x.startswith("OS legs") and "Linux ROCm: not in this branch" in x
                                        for x in r.stdout.splitlines()) and not (td / "w_win").exists(), r.stdout[-400:])
        r = scaf("--pr", "5", "--out", str(td / "n"), "--branch", "amd-ci-pr5n", "--no-suites")
        check("#6 Linux-only flags are dropped for the Windows leg (no refusal)",
              r.returncode == 0 and (td / "n_win" / ".github" / "workflows").is_dir(), (r.stdout + r.stderr)[-400:])
        r = subprocess.run([sys.executable, str(ROOT / "scaffold.py"), "--pr", "5", "--out", str(td / "o"), "--branch", "x"],
                           capture_output = True, text = True, env = {**env, "AMD_CI_SCAFFOLD_PR_INFO": str(td / "missing.json")})
        check("#6 unknown relevance: no Windows branch, the leg is named with the reason",
              r.returncode == 0 and not (td / "o_win").exists() and "Windows relevance unknown" in r.stdout, r.stdout[-300:])
    lx = {"id": "l", "branch": "amd-ci-pr5", "os": "linux", "state": "running", "created": 1}
    wn = {"id": "w", "branch": "amd-ci-pr5-win", "os": "windows", "state": "waiting", "created": 2}
    check("#6 submit names the other leg's ticket", "Windows 11: ticket w (amd-ci-pr5-win, waiting)"
          in q.os_legs_line("amd-ci-pr5", "linux", [lx, wn]), q.os_legs_line("amd-ci-pr5", "linux", [lx, wn]))
    check("#6 ... and says NOT queued when there is none", "Windows 11: NOT queued" in q.os_legs_line("amd-ci-pr6", "linux", [lx]))
    check("#6 a Windows submit names the Linux leg", "this branch runs Windows 11" in q.os_legs_line("amd-ci-pr5-win", "windows", [lx, wn])
          and "Linux ROCm: ticket l" in q.os_legs_line("amd-ci-pr5-win", "windows", [lx, wn]))


def test_scan_1213_fixes() -> None:
    print("\nscan 1213: --no-wait drivers for every user, readable pytest errors, scaffold pre-push checks, kind holds")
    import io  # noqa: PLC0415
    from contextlib import redirect_stderr, redirect_stdout  # noqa: PLC0415
    q = _load(ROOT / "push_queue.py")
    sc = _load(ROOT / "scaffold.py")

    # #4 hold key by scaffold kind; family only for hand-written workflows; measured estimate at 3 samples
    spec = {"targets": [{"probe": "amd_ci/probes/pytest_probe.py", "criteria": "amd_ci/criteria/pytest_no_regression.py",
                         "probe_args": ""}]}
    def T(b, **kw):
        return dict({"dir": "/mnt/disks/x/u/workspace_33/ci", "user": "u", "branch": b, "os": "linux"}, **kw)
    k1, k2 = q.hold_key(T("amd-ci-pr22954-mem", spec = spec)), q.hold_key(T("amd-ci-g1151auto-d9kr", spec = spec))
    check("#4 two scaffold branches of one kind share a key whatever their names",
          k1 == k2 == "u|kind:pytest+pytest_no_regression|linux", f"{k1} {k2}")
    dspec = {"targets": [{"probe": "diffusion_bench/amd/diffusion_probe.py",
                          "criteria": "diffusion_bench/amd/criteria_no_regression.py", "probe_args": "--mode bench"}] * 2}
    check("#4 probe family, criteria and --mode split kinds", q.hold_key(T("x", spec = dspec)) != k1
          and "diffusion+criteria_no_regression+bench" in q.hold_key(T("x", spec = dspec)))
    check("#4 a hand-written workflow keeps the family key", q.hold_key(T("amd-ci-r10-lrocm-rc")) == "u|r-lrocm|linux")
    st = {"holds": {k1: [{"min": 10}, {"min": 30}]}}
    check("#4 two samples: no measured estimate", q.measured_est(st, k1) is None)
    st["holds"][k1].append({"min": 20})
    check("#4 three samples: the median plans the lane", q.measured_est(st, k1) == (20.0, 3), str(q.measured_est(st, k1)))

    # #1 driver dir: shared drivers/ unwritable for this user -> per-user fallback, driver recorded on the ticket
    class _P:
        pid = 2 ** 22 + 12345   # never a live pid in the test

    real_popen = q.subprocess.Popen
    old = {k: os.environ.get(k) for k in ("AMD_CI_QUEUE_DIR", "XDG_CACHE_HOME")}
    try:
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            os.environ["AMD_CI_QUEUE_DIR"], os.environ["XDG_CACHE_HOME"] = str(td / "qd"), str(td / "cache")
            (td / "qd").mkdir()
            q._append_ticket({"id": "t1", "dir": str(td / "w"), "branch": "amd-ci-a", "state": "waiting", "mode": "shared",
                              "os": "linux", "created": 1.0, "user": "someone"})
            q.subprocess.Popen = lambda *a, **kw: _P()
            log = q.spawn_driver("t1")
            mode = oct((td / "qd" / "drivers").stat().st_mode & 0o7777)
            check("#1 the shared drivers/ dir its creator makes is 1777", mode == "0o1777", mode)
            # another user's 0755 drivers/ (12-13: daniel3's) is not writable here; a plain file stands in for it
            q.subprocess.Popen = lambda *a, **kw: _P()
            os.environ["AMD_CI_QUEUE_DIR"] = str(td / "qd2")
            (td / "qd2").mkdir()
            (td / "qd2" / "drivers").write_text("not a dir", encoding = "utf-8")
            q._append_ticket({"id": "t2", "dir": str(td / "w"), "branch": "amd-ci-b", "state": "waiting",
                              "mode": "shared", "os": "linux", "created": 2.0, "user": "someone"})
            with redirect_stderr(io.StringIO()):
                log2 = q.spawn_driver("t2")
            check("#1 an unusable shared drivers/ falls back to a per-user dir instead of starting nothing",
                  bool(log2) and log2.startswith(str(td / "cache")), str(log2))
            os.environ["AMD_CI_QUEUE_DIR"] = str(td / "qd")
            with q.locked_state() as state:
                t1 = next(t for t in state["tickets"] if t["id"] == "t1")
            check("#1 the driver is recorded on the ticket", bool(log) and (t1.get("driver") or {}).get("pid") == _P.pid,
                  str(t1))
            check("#1 a recorded driver that exited reads as dead", q.driver_alive(t1) is False)
            check("#1 the driver's own process reads as alive", q.pid_alive(os.getpid()) is True)
            lane = [dict(t1, mode = "exclusive", group = q.GPU_GROUP), {"id": "n", "state": "waiting", "mode": "exclusive",
                                                                       "group": q.GPU_GROUP, "created": 3.0}]
            fail: set = set()
            with redirect_stdout(io.StringIO()):
                held = q.hold_lane(lane[0], lane, fail, 10.0)
            check("#1 an unreachable head whose owner's driver exited does not hold the lane", held is False and not fail)
            # #6 a stale commit on our own amd-ci-* branch is replaced only when no live ticket uses that branch
            err = " ! [rejected]        HEAD -> amd-ci-a (fetch first)"
            check("#6 own amd-ci-* branch, no live ticket on it: replace with a lease",
                  q._stale_own_branch({"id": "z", "branch": "amd-ci-a"}, err) is True)
            with q.locked_state() as state:
                state["tickets"].append({"id": "live", "branch": "amd-ci-a", "state": "running", "created": 4.0})
            check("#6 a live ticket on the branch: never forced", q._stale_own_branch({"id": "z", "branch": "amd-ci-a"}, err) is False)
            check("#6 not an amd-ci-* branch: never forced", q._stale_own_branch({"id": "z", "branch": "main"}, err) is False)
            check("#6 another push error: never forced",
                  q._stale_own_branch({"id": "z", "branch": "amd-ci-q"}, "remote: Permission denied") is False)
    finally:
        q.subprocess.Popen = real_popen
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    # #6 end to end: a bare remote with a foreign commit on the branch, then the queue's push replaces it
    with _GitIdentity(), tempfile.TemporaryDirectory() as td:
        td = Path(td)
        remote = td / "r.git"
        subprocess.run(["git", "init", "-q", "--bare", str(remote)], check = True)
        other = td / "other"
        _ci_dir(other)
        for c in (["init", "-q"], ["checkout", "-q", "-b", "amd-ci-b"], ["add", "-A"], ["commit", "-q", "-m", "old"],
                  ["push", "-q", str(remote), "HEAD:refs/heads/amd-ci-b"]):
            subprocess.run(["git", "-C", str(other), *c], check = True, capture_output = True)
        old_q = os.environ.get("AMD_CI_QUEUE_DIR")
        os.environ["AMD_CI_QUEUE_DIR"] = str(td / "qd")
        try:
            (td / "qd").mkdir()
            d = td / "w"
            _ci_dir(d)
            (d / "amd_ci" / "probes" / "p.py").write_text("print(2)\n", encoding = "utf-8")
            tk = {"id": "x", "dir": str(d), "branch": "amd-ci-b", "remote": str(remote), "mode": "shared",
                  "os": "linux", "state": "waiting", "created": 7.0, "workflow_digest": q.dir_workflow_digest(d)}
            with redirect_stdout(io.StringIO()) as out, redirect_stderr(io.StringIO()):
                ok = q.push(tk)
            check("#6 a reused amd-ci-* branch with an earlier ticket's commit is replaced, not push_failed",
                  ok is True and tk["state"] == "pushed" and "print(2)" in _remote_files(remote, "refs/heads/amd-ci-b")
                  .get("amd_ci/probes/p.py", "") and "replaced a stale commit" in out.getvalue(), str(tk))
        finally:
            if old_q is None:
                os.environ.pop("AMD_CI_QUEUE_DIR", None)
            else:
                os.environ["AMD_CI_QUEUE_DIR"] = old_q

    # #2a readable pytest errors and the both-states HARNESS label
    crit = _load(ROOT / "criteria" / "pytest_no_regression.py")
    warn = ("/x/pytest_asyncio/plugin.py:217: PytestDeprecationWarning: The configuration option "
            "\"asyncio_default_fixture_loop_scope\" is unset.\nThe event loop scope for asynchronous fixtures will "
            "default to the fixture caching scope.\n\n  warnings.warn(PytestDeprecationWarning(_DEFAULT))\n"
            "ImportError while loading conftest '/w/tests/conftest.py'.\nE   ModuleNotFoundError: No module named 'httpx'\n")
    tail = ("____ ERROR collecting tests/test_a.py ____\nE ModuleNotFoundError: No module named 'httpx'\n"
            "ERROR tests/test_a.py - ModuleNotFoundError: No module named 'httpx'\n")
    arm = {"rc": 2, "stderr_tail": warn, "tail": tail, "errors": ["tests/test_a.py"]}
    g = crit.gates({"base": dict(arm), "head": dict(arm)})
    ran = next(x for x in g if x[0] == "base suite actually ran")
    check("#2a the stderr shown drops the warning block and keeps the real error",
          "httpx" in ran[2] and "PytestDeprecationWarning" not in ran[2], ran[2])
    check("#2a the collection error lines are named", "ERROR collecting tests/test_a.py" in ran[2], ran[2])
    h = [x for x in g if x[2].startswith("HARNESS: collection error at both states")]
    check("#2a the same collection errors at both states are labelled HARNESS", len(h) == 1 and h[0][1] is False, str(g))
    g2 = crit.gates({"base": dict(arm), "head": dict(arm, tail = "ERROR tests/test_b.py - x\n", errors = ["tests/test_b.py"])})
    check("#2a different collection errors are not called the same harness fault",
          not any(x[2].startswith("HARNESS: collection") for x in g2))
    probe_src = (ROOT / "probes" / "pytest_probe.py").read_text(encoding = "utf-8")
    check("#2a the probe sets the pytest-asyncio loop scope when the plugin is installed",
          "asyncio_default_fixture_loop_scope=function" in probe_src and "import pytest_asyncio" in probe_src)

    # #2b the diffusion --state-only refusal runs on every scaffold of the diffusion probe
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        r = subprocess.run([sys.executable, str(ROOT / "scaffold.py"), "--pr", "0", "--out", str(td / "o"),
                            "--branch", "amd-ci-d", "--probe", "diffusion_bench/amd/diffusion_probe.py",
                            "--criteria", "diffusion_bench/amd/criteria_no_regression.py", "--windows",
                            "--probe-args", "--only 'vid_*' --state-only base=trial__a"],
                           capture_output = True, text = True, env = {**os.environ, "AMD_CI_SCAFFOLD_DETECT": "0"})
        check("#2b scaffold.py refuses a base-only --state-only narrowing of the diffusion probe",
              r.returncode != 0 and "--state-only" in (r.stdout + r.stderr) and not (td / "o" / ".github").exists(),
              (r.stdout + r.stderr)[-400:])
    check("#2b scaffold_diffusion's own (cell-based) check is not repeated",
          "AMD_CI_STATE_ONLY_CHECKED" in (ROOT.parent / "diffusion_bench" / "amd" / "scaffold_diffusion.py").read_text(encoding = "utf-8"))

    # #2c tests under the wrong --test-root and a --patch that no longer applies, caught before the push
    files = {"refs/pull/23236/head": {"tests/test_muon.py": b"x"}}
    def fetch(repo, ref, path):
        return files.get(ref, {}).get(path, False)

    def A(**kw):
        return type("A", (), dict({"probe": "amd_ci/probes/pytest_probe.py", "patch": None, "pr": 23236,
                                   "test_root": None, "repo": "https://github.com/unslothai/unsloth",
                                   "tests": ["tests/test_muon.py"]}, **kw))()
    why = sc.tests_root_problem(A(), fetch)
    check("#2c a test file only at the checkout root is refused under studio/backend, naming --test-root .",
          bool(why) and "--test-root ." in why, str(why))
    check("#2c the right --test-root passes", sc.tests_root_problem(A(test_root = "."), fetch) is None)
    check("#2c a directory selection and an unreadable GitHub check nothing",
          sc.tests_root_problem(A(tests = ["tests/"]), fetch) is None
          and sc.tests_root_problem(A(), lambda *a: None) is None)
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        patch = td / "fix.diff"
        patch.write_text("diff --git a/m.py b/m.py\n--- a/m.py\n+++ b/m.py\n@@ -1 +1 @@\n-a = 1\n+a = 2\n", encoding = "utf-8")
        ok = sc.patch_applies_remote(patch, "0" * 40, "unslothai/unsloth", lambda r, ref, p: b"a = 1\n")
        bad = sc.patch_applies_remote(patch, "0" * 40, "unslothai/unsloth", lambda r, ref, p: b"a = 9\n")
        gone = sc.patch_applies_remote(patch, "0" * 40, "unslothai/unsloth", lambda r, ref, p: None)
        check("#2c a remote patch check: applies / does not apply / unknown",
              ok[0] == "ok" and bad[0] == "fail" and gone[0] == "skip", f"{ok} {bad} {gone}")

    # #6 setup check retries a transient hipBLAS error once
    sc_chk = _load(ROOT / "lib" / "amd_setup_check.py")
    check("#6 HIPBLAS_STATUS_INVALID_VALUE counts as transient, a CPU torch does not",
          bool(sc_chk.TRANSIENT.search("CUDA error: HIPBLAS_STATUS_INVALID_VALUE when calling"))
          and not sc_chk.TRANSIENT.search("torch.cuda.is_available() is False"))


def test_scan_1214_fixes() -> None:
    print("\nscan 1214: announce dir lint, submit-time harness checks, short tickets first, --tests prefix, kind holds, "
          "PATCH_BASE fetch")
    import io  # noqa: PLC0415
    import tempfile  # noqa: PLC0415
    from contextlib import redirect_stderr, redirect_stdout  # noqa: PLC0415
    q = _load(ROOT / "push_queue.py")
    sc = _load(ROOT / "scaffold.py")
    lw = _load(ROOT / "lib" / "lint_workflow.py")
    st_mod = _load(ROOT / "lib" / "states.py")

    # #1 E114: announce.py must read a directory an --out-dir of its job writes
    bad = {"jobs": {"gpu": {"steps": [{"run": 'python d.py \\\n  --out-dir "$W/out/gpu0"\n'
                                              'python3 "$G/amd_ci/lib/announce.py" "$W/out/gpu"'}]}}}
    ok = {"jobs": {"gpu": {"steps": [{"run": 'python d.py --out-dir "$W/out/gpu"\n'
                                             'python3 "$G/amd_ci/lib/announce.py" "$W/out/gpu"'}]}}}
    win = {"jobs": {"w": {"steps": [{"run": '& py d.py `\n  --out-dir "$env:AMD_CI_WORK\\out\\windows" `\n  --x\n'
                                            '& py "$env:G\\amd_ci\\lib\\announce.py" `\n  "$env:AMD_CI_WORK\\out\\windows"'}]}}}
    check("#1 E114 when announce.py reads out/gpu but the arm wrote out/gpu0",
          [f[0] for f in lw.lint_announce(bad)] == ["E114"], str(lw.lint_announce(bad)))
    check("#1 no E114 when they agree (bash and PowerShell continuations)", lw.lint_announce(ok) == [] == lw.lint_announce(win))
    for t in ("workflow.yml", "workflow_windows.yml"):
        import yaml  # noqa: PLC0415
        doc = yaml.safe_load((ROOT / "templates" / t).read_text(encoding = "utf-8"))
        check(f"#1 the template {t} passes E114", lw.lint_announce(doc) == [])

    # #2 submit refuses a hand-written / generated workflow with either fault
    def wdir(body: str) -> Path:
        d = Path(tempfile.mkdtemp())
        (d / ".github" / "workflows").mkdir(parents = True)
        (d / ".github" / "workflows" / "x.yml").write_text(body)
        return d
    head = "name: x\non: push\njobs:\n  gpu:\n    runs-on: [self-hosted, Linux]\n    steps:\n      - run: |\n"
    e114 = wdir(head + '          python amd_ci/lib/differential.py --out-dir "$W/out/gpu0"\n'
                       '          python3 amd_ci/lib/announce.py "$W/out/gpu"\n')
    check("#2 check_dir refuses the announce mismatch (E114)", "E114" in (q.workflow_problems(e114, [
        (e114 / ".github/workflows/x.yml").read_text()]) or ""))
    so = head + ('          python amd_ci/lib/differential.py \\\n            --probe diffusion_bench/amd/diffusion_probe.py \\\n'
                 '            --criteria diffusion_bench/amd/criteria_no_regression.py \\\n'
                 '            --out-dir "$W/out/gpu" -- --only a --only b --state-only base=a\n'
                 '          python3 amd_ci/lib/announce.py "$W/out/gpu"\n')
    d2 = wdir(so)
    why = q.workflow_problems(d2, [so])
    if (ROOT.parent / "diffusion_bench" / "amd" / "scaffold_diffusion.py").is_file():
        check("#2 a base-narrower --state-only through the diffusion probe is refused at submit",
              bool(why) and "narrows the base" in why, str(why))
        same = so.replace("--state-only base=a", "--state-only base=a --state-only base=b")
        check("#2 the same cells at both states pass", q.workflow_problems(d2, [same]) is None)
        # 12-15: the PowerShell form (quoted `$env:` path to differential.py, backtick continuations) used to be
        # skipped: the match began inside the quoted path and shlex refused the unpaired quote
        win = ("name: x\non: push\njobs:\n  gpu:\n    runs-on: [self-hosted, Windows]\n    steps:\n"
               "      - shell: powershell\n        run: |\n"
               '          "$env:AMD_CI_PY" -c "print(1)"\n'
               '          & $env:AMD_CI_PY "$env:GITHUB_WORKSPACE\\amd_ci\\lib\\differential.py" `\n'
               '            --probe "$env:GITHUB_WORKSPACE/diffusion_bench/amd/diffusion_probe.py" `\n'
               '            --criteria "$env:GITHUB_WORKSPACE/diffusion_bench/amd/criteria_no_regression.py" `\n'
               '            --out-dir "$env:AMD_CI_WORK\\out\\windows" `\n'
               "            --python \"$env:AMD_CI_PY\" -- -- --only a --only b --state-only 'base=a'\n"
               '          & $env:AMD_CI_PY "$env:GITHUB_WORKSPACE\\amd_ci\\lib\\announce.py" "$env:AMD_CI_WORK\\out\\windows"\n')
        why_w = q.workflow_problems(d2, [win])
        check("#2 the PowerShell form of a base-narrower --state-only is refused too",
              bool(why_w) and "narrows the base" in why_w, str(why_w))
        check("#2 the PowerShell form with the same cells at both states passes",
              q.workflow_problems(d2, [win.replace("'base=a'", "'base=a' --state-only 'base=b'")]) is None)
        check("#2 bash `\"$AMD_CI_PY\" amd_ci/lib/differential.py` is not read from the closing quote of $AMD_CI_PY",
              "narrows the base" in (q.workflow_problems(d2, [so.replace("python amd_ci/lib/differential.py",
                                                                        '"$AMD_CI_PY" amd_ci/lib/differential.py')]) or ""))
        broken = win.replace('"$env:GITHUB_WORKSPACE\\amd_ci\\lib\\differential.py"',
                             '"$env:GITHUB_WORKSPACE\\amd_ci\\lib\\differential.py')
        why_b = q.workflow_problems(d2, [broken])
        check("#2 a differential call that cannot be parsed is refused (fail closed), not skipped",
              bool(why_b) and why_b.startswith("could not parse"), str(why_b))

    # 12-15: push failures are shown by `status` for an hour with git's own error (they never push, so no run)
    now = time.time()
    pf = [{"id": "pf1", "state": "done", "conclusion": "push_failed", "os": "linux", "branch": "amd-ci-x",
           "user": "u", "ended_at": now - 60, "last_error": "git init: fatal: cannot mkdir .git: Permission denied"},
          {"id": "pf2", "state": "done", "conclusion": "push_failed", "os": "linux", "branch": "amd-ci-old",
           "user": "u", "ended_at": now - 2 * q.FAILED_SHOW_S, "last_error": "old"},
          {"id": "pf3", "state": "done", "conclusion": "push_failed", "os": "linux", "branch": "amd-ci-theirs",
           "user": "v", "ended_at": now - 60, "last_error": "theirs"},
          {"id": "ok1", "state": "done", "conclusion": "success", "os": "linux", "branch": "amd-ci-ok",
           "user": "u", "ended_at": now - 60}]
    fl = q.failed_lines(pf, "u", now)
    check("status lists this user's recent push failure with git's error, not old / other users' / successes",
          len(fl) == 1 and "amd-ci-x" in fl[0] and "Permission denied" in fl[0] and "no run" in fl[0], str(fl))
    with tempfile.TemporaryDirectory() as td:
        blocker = Path(td) / "ci"
        blocker.mkdir()
        (blocker / ".git").mkdir()
        (blocker / ".git" / "HEAD").write_text("garbage\n")   # a broken repo: git fails with a message
        tk = {"id": "gi", "mode": "shared", "state": "waiting", "os": "linux", "created": 0, "branch": "amd-ci-gi",
              "dir": str(blocker), "user": None}
        q.push(tk)
        check("a failed git step in push() keeps git's stderr in last_error",
              "fatal" in (tk.get("last_error") or "").lower() or "not a git" in (tk.get("last_error") or "").lower(),
              str(tk.get("last_error")))
        # `cancel --branch B` (daniel3 ws17 hit an argparse error), and a clear error for neither / both
        env = dict(os.environ, AMD_CI_QUEUE_DIR = str(Path(td) / "q"))
        pq = [sys.executable, str(ROOT / "push_queue.py"), "cancel"]
        r1 = subprocess.run(pq + ["--branch", "amd-ci-nope"], capture_output = True, text = True, env = env)
        r2 = subprocess.run(pq, capture_output = True, text = True, env = env)
        check("cancel --branch is accepted and looks the branch up like a positional",
              r1.returncode == 1 and "no live ticket 'amd-ci-nope'" in r1.stderr, r1.stderr[-300:])
        check("cancel with no ticket names both forms",
              r2.returncode == 2 and "cancel --branch <branch>" in r2.stderr, r2.stderr[-300:])

    # #3 a ticket estimated at SHORT_MIN or less goes first, unless a --long ticket past LONG_DEFER waits
    now = time.time()
    def X(i, ws, created, **kw):
        return dict({"id": i, "mode": "exclusive", "state": "waiting", "os": "linux", "created": created,
                     "dir": f"/mnt/disks/x/u/workspace_{ws}/ci", "user": "u", "branch": i}, **kw)
    a, b, c = X("ser1", 81, now - 900, est_min = 120), X("ser2", 81, now - 800, est_min = 120), X("pr", 38, now - 60, est_min = 10)
    check("#3 a 10 min ticket goes ahead of 120 min ones", [t["id"] for t in q.exclusive_order([a, b, c], q._group(a), now)][0] == "pr")
    u = X("unk", 38, now - 60)
    check("#3 no estimate keeps the round robin order",
          [t["id"] for t in q.exclusive_order([a, b, u], q._group(a), now)] == ["ser1", "unk", "ser2"])
    old = X("lg", 33, now - q.LONG_DEFER_S - 60, long = True, est_min = 240)
    check("#3 nothing passes a --long ticket past LONG_DEFER",
          [t["id"] for t in q.exclusive_order([old, c], q._group(c), now)][0] == "lg")

    # #4 --probe-args --tests repeating the subdir prefix
    err = io.StringIO()
    with redirect_stderr(err):
        got = sc.strip_subdir_prefix("--tests studio/backend/tests/test_x.py --cold", "studio/backend")
    check("#4 the leading --subdir is dropped from --probe-args --tests (pr23451)",
          got == "--tests tests/test_x.py --cold" and "dropped the leading studio/backend/" in err.getvalue(), got)
    check("#4 a probe's own --subdir wins", sc.strip_subdir_prefix("--subdir . --tests studio/backend/x.py", "studio/backend")
          == "--subdir . --tests studio/backend/x.py")

    # #6 hold history per unix user and probe family; older keys still count; owner ratio over the newest 5
    sp = {"targets": [{"probe": "amd_ci/probes/a8r10_probe.py", "criteria": "amd_ci/criteria/c.py", "probe_args": ""}]}
    sp2 = {"targets": [{"probe": "amd_ci/probes/a7r9_probe.py", "criteria": "amd_ci/criteria/c.py", "probe_args": ""}] * 2}
    k1 = q.hold_key({"dir": "/mnt/disks/x/u/workspace_81/ci", "user": "u", "spec": sp, "os": "linux"})
    k2 = q.hold_key({"dir": "/mnt/disks/x/u/workspace_52/ci", "user": "u", "spec": sp2, "os": "linux"})
    check("#6 one user's variants of a probe family share a key across workspaces and target counts", k1 == k2 == "u|kind:ar+c|linux",
          f"{k1} {k2}")
    st = {"holds": {"u/workspace_81|kind:a8r10_probe+c/1|linux": [{"min": 10, "t": 1}, {"min": 20, "t": 2}],
                    "u/workspace_52|kind:a7r9_probe+c/2|linux": [{"min": 30, "t": 3}]}}
    check("#6 older per-workspace keys fold into the new one", q.measured_est(st, k1) == (20.0, 3), str(q.measured_est(st, k1)))
    st = {"tickets": [], "holds": {"u|x|linux": [{"min": m, "est": 100, "t": i} for i, m in
                                                 enumerate([10, 10, 10, 10, 10, 100, 100, 100, 100, 100])]}}
    check("#6 the owner ratio uses the newest 5 runs", q.owner_ratios(st, "u", last = 5) == [1.0] * 5)
    check("#6 a ratio inside 0.5-1.5 warns nothing", q.est_warning(st, "u|new|linux", 100) is None)
    st["holds"]["u|x|linux"] += [{"min": 160, "est": 100, "t": 20 + i} for i in range(5)]
    check("#6 a ratio of 1.6 warns", bool(q.est_warning(st, "u|new|linux", 100)))

    # #7 a PATCH_BASE the clone lacks is fetched from origin
    d = Path(tempfile.mkdtemp())
    g = lambda *a, cwd: subprocess.run(["git", *a], cwd = cwd, check = True, capture_output = True, text = True).stdout.strip()  # noqa: E731
    (d / "up").mkdir()
    g("init", "-q", cwd = d / "up")
    g("-c", "user.name=a", "-c", "user.email=a@b", "commit", "-q", "--allow-empty", "-m", "1", cwd = d / "up")
    g("clone", "-q", str(d / "up"), str(d / "cl"), cwd = d)
    g("checkout", "-q", "-b", "side", cwd = d / "up")
    g("-c", "user.name=a", "-c", "user.email=a@b", "commit", "-q", "--allow-empty", "-m", "2", cwd = d / "up")
    sha = g("rev-parse", "HEAD", cwd = d / "up")
    g("config", "uploadpack.allowAnySHA1InWant", "true", cwd = d / "up")
    with redirect_stdout(io.StringIO()):
        got = st_mod.resolve_commit(d / "cl", sha)
    check("#7 resolve_commit fetches a commit the clone lacks", got == sha, got)


def test_shared_turns_and_control_jobs() -> None:
    print("\nscan 1223: shared tickets take turns between owners; a linux-control job holds no Linux slot")
    import yaml  # noqa: PLC0415
    q = _load(ROOT / "push_queue.py")
    def T(i, ws, created, state = "waiting", os_ = "linux", **kw):
        return {"id": i, "mode": "shared", "state": state, "os": os_, "created": created,
                "dir": f"/mnt/disks/x/ubuntu/workspace_{ws}/ci", "user": "ubuntu", **kw}
    cap = {"linux": 4, "windows": 2}
    sweep = [T(f"r{i}", 49, 0, "running", pushed_at = 10 + i) for i in range(3)] + [T(f"s{i}", 49, 1 + i) for i in range(9)]
    other = [T("o1", 6, 50), T("o2", 6, 51), T("p1", 81, 52)]
    got = q.plan(sweep + other, cap, now = 60)
    check("the free slot goes to another owner, not to the sweep's oldest ticket", got == ["o1"], str(got))
    check("a slot is never left free for want of another owner", q.plan(sweep, cap, now = 60) == ["s0"])
    order = [t["id"] for t in q.shared_order(sweep + other)]
    check("one turn per owner per round, oldest first within an owner", order[:5] == ["o1", "p1", "s0", "o2", "s1"]
          and [x for x in order if x[0] == "s"] == [f"s{i}" for i in range(9)], str(order))
    check("queue_position follows it", q.queue_position(sweep + other, "p1") == 2)
    done = [T("d", 6, 0, "done", pushed_at = 99)]
    got = [t["id"] for t in q.shared_order(done + [T("a", 6, 1), T("b", 49, 2)])]
    check("a finished ticket's push counts as its owner's turn", got == ["b", "a"], str(got))
    got = [t["id"] for t in q.shared_order(done + [T("a", 6, 1), T("b", 49, 2), T("w", 6, 3, os_ = "windows")])]
    check("but not on the other OS", got.index("w") < got.index("a"), str(got))
    check("an evicted ticket still goes first", q.plan(sweep + other + [T("ev", 49, 99, priority = -1)], cap, now = 60) == ["ev"])

    tick = {"owner_tick_at": q.LONG_DEFER_S}
    big = [T(f"r{i}", 49, 0, "running", pushed_at = 1) for i in range(3)] + [T("big", 6, 1, slots = 3, **tick), T("s", 49, 2)]
    check("a ticket that needs more slots than are free is passed over", q.plan(big, cap, now = 60) == ["s"])
    check("until it has waited LONG_DEFER_S: then it keeps what frees up", q.plan(big, cap, now = 1 + q.LONG_DEFER_S) == [])
    big[0]["state"] = big[1]["state"] = "done"
    check("and goes once they are enough", q.plan(big, cap, now = 1 + q.LONG_DEFER_S) == ["big"])
    # A long queue drains: every ticket goes, though two owners keep adding tickets.
    live, waited = [T("big", 7, 0, slots = 3)] + [T(f"a{i}", 49, i) for i in range(40)], {}
    for step in range(400):
        now = 600.0 * step
        live[0]["owner_tick_at"] = now
        live += [T(f"n{ws}-{step}", ws, now) for ws in (6, 81) if step < 200]
        for t in live:
            if t["state"] == "running" and now - t["pushed_at"] >= 1800:
                t["state"] = "done"
        for i in q.plan(live, cap, now = now):
            t = next(t for t in live if t["id"] == i)
            t.update(state = "running", pushed_at = now)
            waited[i] = now - t["created"]
    check("no ticket starves (its owner ticks)", len(waited) == len(live) and waited["big"] < 2 * q.LONG_DEFER_S, str(waited.get("big")))

    full = [T(f"l{i}", 49, 0, "running") for i in range(4)]
    old = T("w", 6, 1, os_ = "windows", slots_by_os = {"linux": 1, "windows": 1})   # as an older copy queues it
    check("a Windows ticket does not wait for a Linux slot", q.plan(full + [old], cap, now = 60) == ["w"])
    held = [dict(old, id = f"w{i}", state = "running", slots_by_os = {"linux": 1}) for i in range(2)]
    check("a ticket with no other job keeps its count", all(q._slot_counts(t) == {"linux": 1} for t in held))
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        (d / ".github" / "workflows").mkdir(parents = True)
        lin, win = ["self-hosted", "Linux"], ["self-hosted", "Windows"]
        def slots(jobs):
            (d / ".github" / "workflows" / "x.yml").write_text(yaml.safe_dump({"jobs": jobs}), encoding = "utf-8")
            return q.slots_by_os(d, q.workflow_traits(d)[1]), len(q.control_jobs(d))
        ctl = {"runs-on": lin, "name": "PR 1 linux control (selector diagnosis)"}
        check("linux-control is not counted, by key or by name",
              slots({"w": {"runs-on": win}, "linux-control": {"runs-on": lin}}) == ({"windows": 1}, 1)
              and slots({"w": {"runs-on": win}, "ctl": ctl}) == ({"windows": 1}, 1))
        check("a real Linux job of a Windows branch is", slots({"w": {"runs-on": win}, "b": {"runs-on": lin}, "c": ctl})
              == ({"linux": 1, "windows": 1}, 1))
        check("nor is a Linux branch's job left out for its name", slots({"c": ctl}) == ({"linux": 1}, 0))


def test_one_owner_holds_at_most_half_while_others_wait() -> None:
    print("\nscan 1225c: one owner holds at most half of an OS's shared slots while others wait")
    q = _load(ROOT / "push_queue.py")

    def T(i, ws, created, state = "waiting", os_ = "linux", **kw):
        return {"id": i, "branch": i, "mode": "shared", "state": state, "os": os_, "created": created,
                "dir": f"/x/daniel2/workspace_{ws}/ci", "user": "daniel2", **kw}

    def run(n, ws = 49):
        return [T(f"r{ws}-{i}", ws, 0, "running", pushed_at = 1) for i in range(n)]

    sweep = [T(f"s{i}", 49, 10 + i) for i in range(20)]
    go = lambda ts, cap = 8, now = 60, **kw: q.plan(ts, {"linux": cap, "windows": 4}, now = now, **kw)  # noqa: E731
    check("alone it may fill every slot", go(run(3) + sweep) == [f"s{i}" for i in range(5)])
    many = [T(f"o{i}", 6, 30 + i) for i in range(9)]
    got = go(run(3) + sweep + many)
    check("others wait: one more to its half, the rest to them", sorted(got) == ["o0", "o1", "o2", "o3", "s0"], str(got))
    check("over half already: nothing for it, nothing stopped", go(run(7) + sweep + many) == ["o0"])
    got = go(run(4) + sweep + many[:1])
    check("what the others leave free is its own, in its order", got == ["o0", "s0", "s1", "s2"], str(got))
    win = [T("w", 6, 5, os_ = "windows")]
    full = [T(f"b{i}", 81, 0, "running", os_ = "windows", pushed_at = 1) for i in range(4)]
    check("a ticket that waits for the other OS does not count", len(go(run(4) + sweep + full + win)) == 4)
    check("two owners fill an odd cap", len(go(run(4) + run(4, 6) + sweep + many, 9)) == 1)

    two = [T("two", 49, 5, slots = 2)]
    check("its later tickets do not pass one that is held back", go(run(3) + two + sweep + many) == ["o0", "o1", "o2", "o3"])
    check("which goes once there is room in its half", "two" in go(run(2) + two + sweep + many))
    check("one larger than half goes once its owner has nothing else there",
          go(run(1) + [T("six", 49, 5, slots = 6)] + [T("o", 6, 9, "waiting")]) == ["o", "six"]
          and "six" in go([T("six", 49, 5, slots = 6)] + many[:1]))
    tick = {"owner_tick_at": 1.0 + q.LONG_DEFER_S}
    late = run(2) + run(3, 6) + run(2, 7) + [T("two", 49, 5, slots = 2, **tick)] + [dict(t, **tick) for t in many]
    check("its two-slot ticket keeps its reserve", go(late, now = 6 + q.LONG_DEFER_S) == [])

    gone = [T("far", 6, 5, owner_tick_at = 50)]      # another user's, which this tick cannot push
    check("a ticket this tick cannot push counts while its owner ticks", go(run(4) + sweep, passed = gone) == []
          and len(go(run(4) + sweep, now = 60 + q.NOTMINE_HOLD_S, passed = gone)) == 4)

    # Three owners that never stop asking, and tickets of every size: all of them go.
    live, waited = [T("two", 49, 0, slots = 2), T("six", 49, 0, slots = 6), T("two6", 6, 0, slots = 2)], {}
    for step in range(500):
        now = 600.0 * step
        if step < 250:
            live += [T(f"a{step}-{i}", 49, now) for i in range(3)] + [T(f"{ws}-{step}", ws, now) for ws in (6, 81)]
        for t in live:
            t["owner_tick_at"] = now
            if t["state"] == "running" and now - t["pushed_at"] >= 1800:
                t["state"] = "done"
        for i in go(live, now = now):
            t = next(t for t in live if t["id"] == i)
            t.update(state = "running", pushed_at = now)
            waited[i] = now - t["created"]
    check("no ticket starves", len(waited) == len(live) and max(waited[i] for i in ("two", "six", "two6")) < 2 * q.LONG_DEFER_S,
          f"{len(waited)} of {len(live)}, {[waited.get(i) for i in ('two', 'six', 'two6')]}")


def test_slots_kept_for_another_users_ticket() -> None:
    print("\nscan 1225: slots kept for a multi-slot ticket reach its owner's tick, and only while the owner ticks")
    import io  # noqa: PLC0415
    from contextlib import redirect_stdout  # noqa: PLC0415
    q = _load(ROOT / "push_queue.py")
    new = time.time()
    old = new - q.LONG_DEFER_S - 60

    def T(i, user, created, state = "waiting", **kw):
        return {"id": i, "branch": i, "mode": "shared", "state": state, "os": "linux", "created": created,
                "dir": f"/x/{user}/workspace_{user}/ci", "user": user, **kw}

    def go(tickets, me, cap = 4):
        pushed = []

        def push(t):
            if t["user"] != me:
                raise q.NotMine(t["dir"])
            pushed.append(t["id"])
            t.update(state = "pushed", pushed_at = time.time())
            return True
        with redirect_stdout(io.StringIO()):
            q.dispatch(tickets, {"linux": cap, "windows": 2}, push_fn = push)
        return pushed

    def lane(*tickets, busy = 1):
        return [T(f"r{i}", "u1", old, "running", pushed_at = 1) for i in range(busy)] + list(tickets) \
            + [T(f"s{i}", "u1", new + i) for i in range(3)]
    big = lambda i = "big", user = "u2", ago = 60.0, **kw: T(i, user, old, slots = 2, owner_tick_at = new - ago, **kw)  # noqa: E731

    ts = lane(big())
    check("another user's tick pushes into the other free slot only", go(ts, "u1") == ["s0"])
    check("and again nothing on its next tick", go(ts, "u1") == [])
    check("the owner's tick then gets both slots", go(ts, "u2") == ["big"])
    ts = lane(big(ago = q.NOTMINE_HOLD_S + 1))
    check("an owner that no longer ticks gets no slot kept", go(ts, "u1") == ["s0", "s1", "s2"])
    ts = lane(big(ago = q.NOTMINE_HOLD_S + 1), busy = 3)
    check("nor does its ticket block the one free slot", go(ts, "u1") == ["s0"])
    ts = lane(big(), busy = 3)
    check("with an owner that ticks the one free slot waits for a second", go(ts, "u1") == [])
    ts[0]["state"] = "done"
    check("which the other user's tick leaves alone too", go(ts, "u1") == [] and go(ts, "u2") == ["big"])
    ts = lane(big("b1"), big("b2", "u3"), busy = 0)
    check("two such tickets of two users keep two slots each", go(ts, "u1") == [] and go(ts, "u3") == ["b2"] and go(ts, "u2") == ["b1"])
    ts = lane(T("one", "u2", old, owner_tick_at = new))
    check("a single-slot ticket too: u1, over half by now, leaves it the last one", go(ts, "u1") == ["s0", "s1"] and go(ts, "u1") == [])
    check("until its owner's tick", go(ts, "u2") == ["one"])

    # Through tick(): it marks this user's waiting tickets, no one else's.
    with tempfile.TemporaryDirectory() as td:
        env, os.environ["AMD_CI_QUEUE_DIR"] = os.environ.get("AMD_CI_QUEUE_DIR"), td
        try:
            with q.locked_state() as st:
                st["tickets"] = [T("mine", q.getpass.getuser(), old, slots = 2), T("theirs", "someone-else", old, slots = 2)]
            q.retry_cancels, q.dispatch = (lambda *a, **k: []), (lambda *a, **k: None)
            q.tick(4, probe = lambda: (True, ""))
            with q.locked_state() as st:
                got = {t["id"]: bool(t.get("owner_tick_at")) for t in st["tickets"]}
            check("a tick marks its own user's tickets", got == {"mine": True, "theirs": False}, str(got))
        finally:
            os.environ.pop("AMD_CI_QUEUE_DIR") if env is None else os.environ.update(AMD_CI_QUEUE_DIR = env)


def test_a_run_waiting_for_a_hosted_job_gives_its_slot_back() -> None:
    print("\nscan 1225: a run whose unfinished jobs all run elsewhere holds no gfx1151 slot for long")
    q = _load(ROOT / "push_queue.py")
    names = {"linux": ["GPU check"], "other": ["hosted build"]}
    hosted, gpu = {"name": "hosted build", "status": "queued"}, {"name": "GPU check", "status": "queued"}
    t = {"job_names": names}
    check("only the hosted job is open", q.waits_elsewhere(t, [hosted]))
    check("a listed GPU job is ours", not q.waits_elsewhere(t, [hosted, gpu]))
    check("an unknown job is not taken for a hosted one", not q.waits_elsewhere(t, [hosted, {"name": "x", "status": "queued"}]))
    check("nor is one name for both", not q.waits_elsewhere({"job_names": {"linux": ["a"], "other": ["a"]}}, [{"name": "a", "status": "queued"}]))
    check("a run with every job done waits for nothing", not q.waits_elsewhere(t, [dict(hosted, status = "completed")]))
    with tempfile.TemporaryDirectory() as td:
        env, os.environ["AMD_CI_QUEUE_DIR"] = os.environ.get("AMD_CI_QUEUE_DIR"), td
        try:
            now = time.time()
            base = {"mode": "shared", "os": "linux", "created": now, "user": "u"}
            with q.locked_state() as st:
                st["tickets"] = [dict(base, id = "a", branch = "a", state = "pushed", pushed_at = now - 60, job_names = names),
                                 dict(base, id = "l", branch = "l", state = "waiting")]
            jobs, reads, status = [hosted], [], ["queued"]
            q.branch_runs = lambda branches: {"a": [{"databaseId": 7, "status": status[0], "createdAt": "2099-01-01T00:00:00Z"}]}
            q.run_jobs = lambda r: reads.append(r) or list(jobs)
            q.retry_cancels = lambda *a, **k: []
            q._rest_latest_run = lambda *a: None
            q.push = lambda t: False
            q.FRESH_S = -1

            def held(**kw):
                with q.locked_state() as st:
                    next(t for t in st["tickets"] if t["id"] == "a").update(kw)
                q.tick({"linux": 1}, probe = lambda: (True, ""))
                with q.locked_state() as st:
                    a = next(t for t in st["tickets"] if t["id"] == "a")
                    return a["state"], q._held_slots(a)["linux"]
            check("a fresh push keeps its slot, unread", held() == ("pushed", 1) and not reads, str(reads))
            check("after HOSTED_WAIT_S it gives it back", held(pushed_at = now - q.HOSTED_WAIT_S - 1) == ("pushed", 0) and len(reads) == 1)
            check("and is not read on every tick", held() == ("pushed", 0) and len(reads) == 1)
            jobs[:], status[0] = [dict(hosted, status = "completed"), gpu], "in_progress"
            check("its GPU job takes the slot again", held(jobs_at = 1) == ("running", 1), str(reads))
            jobs[1] = dict(gpu, status = "completed")
            check("until it has ended", held(jobs_at = 1) == ("running", 0) and len(reads) == 3)
            held(jobs_at = 1)
            check("then the run is not read again", len(reads) == 3, str(reads))
            a = dict(base, id = "a", state = "pushed", run_id = 7, jobs_at = 5.0, pushed_at = 9.0, finished = {"run": 7, "slots": {"linux": 1}})
            check("a later push counts in full", q._held_slots(a) == {"linux": 1})
        finally:
            os.environ.pop("AMD_CI_QUEUE_DIR") if env is None else os.environ.update(AMD_CI_QUEUE_DIR = env)


def test_an_older_toolkit_copy_is_refused_at_submit() -> None:
    print("\nscan 1225: a branch with an older copy of the toolkit names no failed gate")
    q = _load(ROOT / "push_queue.py")
    new = (ROOT / "lib" / "differential.py").read_text(encoding = "utf-8")
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        (d / "amd_ci" / "lib").mkdir(parents = True)
        f = d / "amd_ci" / "lib" / "differential.py"
        call = "python amd_ci/lib/differential.py --criteria "
        plain, diffusion = [call + "amd_ci/criteria/x.py"], [call + "diffusion_bench\\amd\\criteria_no_regression.py"]
        f.write_text(new, encoding = "utf-8")
        check("this version is fine", q.old_toolkit(d, plain) is None and q.old_toolkit(d, diffusion) is None)
        f.write_text(new.replace("stop_before_head", "x"), encoding = "utf-8")
        check("one that cannot stop early is old for a diffusion run only",
              q.old_toolkit(d, plain) is None and "head arm" in (q.old_toolkit(d, diffusion) or ""))
        f.write_text(new.replace("failed_gates", "x"), encoding = "utf-8")
        why = q.old_toolkit(d, plain) or ""
        check("one without the gate's name is refused, with the command that refreshes it", f"cp {ROOT / 'lib' / 'differential.py'} {f}" in why, why)
        subprocess.run(why.split("again: ")[1], shell = True, check = True)
        check("which does", q.old_toolkit(d, plain) is None)
        f.write_text("print('my own harness')\n", encoding = "utf-8")
        check("a file that is not ours is left alone", q.old_toolkit(d, plain) is None)


def test_finished_runs_carry_their_verdict() -> None:
    print("\nscan 1225: a finished run shows its verdict beside GitHub's result, read once")
    import io  # noqa: PLC0415
    from contextlib import redirect_stderr, redirect_stdout  # noqa: PLC0415
    q = _load(ROOT / "push_queue.py")
    ann = _load(ROOT / "lib" / "announce.py")

    def said(verdict, why, diagnostic = False):
        """(job, title, message) as GitHub keeps announce.py's own output."""
        with tempfile.TemporaryDirectory() as td:
            if verdict:
                (Path(td) / "verdict.json").write_text(json.dumps({"verdict": verdict, "why": why, "diagnostic": diagnostic}), encoding = "utf-8")
            out, argv, sys.argv = io.StringIO(), sys.argv, ["announce.py", td]
            try:
                with redirect_stdout(out):
                    ann.main()
            finally:
                sys.argv = argv
        m = re.match(r"::\w+ title=(.*?)::(.*)", out.getvalue().strip())
        return "GPU", m[1], m[2]
    node = ("GPU", "", "Node.js 20 is deprecated.")
    gate = said("INCONCLUSIVE", "gate failed: base ran (rc=2)")
    one = lambda n: q.verdict_of([node, n])  # noqa: E731
    check("a failed gate is named", one(gate) == ("INCONCLUSIVE", "gate failed: base ran (rc=2)"), str(one(gate)))
    check("a diagnostic run is no pass", one(said("INCONCLUSIVE", "no head", True)) == ("INCONCLUSIVE (diagnostic run)", "no head"))
    check("a run without verdict.json has none", one(said(None, "")) ==
          ("no verdict", "the differential did not complete, so this job has no result"), str(one(said(None, ""))))
    check("nor one that announced nothing", q.verdict_of([node]) == ("no verdict", "the run ended without one"))
    two = q.verdict_of([said("NO_REGRESSION", "fine"), ("suites", *gate[1:])])
    check("of two jobs the worse one leads", two == ("INCONCLUSIVE", "gate failed: base ran (rc=2) [also NO_REGRESSION]"), str(two))
    batch = [said("NO_REGRESSION", "fine"), ("GPU", "AMD CI outcome: PASS", "q1 (PR 5): NO_REGRESSION - fine"),
             ("GPU", "AMD CI outcome: HARNESS_ERROR", "q2 (PR 6): MISSING - no verdict.json: died"), ("[q1] suites", *said("REGRESSION", "t1")[1:])]
    check("a pack's targets are kept apart", [q.verdict_of(batch, x) for x in ("q1", "q2")] ==
          [("REGRESSION", "t1 [also NO_REGRESSION]"), ("no verdict", "no verdict.json: died")], str([q.verdict_of(batch, x) for x in ("q1", "q2")]))
    check("and all are in the pack's line", q.verdict_of(batch) == ("no verdict", "q2: no verdict.json: died [also REGRESSION, NO_REGRESSION]"),
          str(q.verdict_of(batch)))

    # Through tick(), `wait` and `status`: shared, exclusive, a pack, a custom workflow, a cancelled run.
    with tempfile.TemporaryDirectory() as td:
        env, os.environ["AMD_CI_QUEUE_DIR"] = os.environ.get("AMD_CI_QUEUE_DIR"), td
        try:
            def T(i, run, mode = "shared", **kw):
                return {"id": i, "branch": i, "mode": mode, "os": "linux", "created": time.time(), "user": q.getpass.getuser(), "state": "running",
                        "run_id": run, "pushed_at": 1.0, "dir": td, "judged": True, "gpu_jobs": ["GPU"] if mode == "exclusive" else [], **kw}
            with q.locked_state() as st:
                st["tickets"] = [T("sh", 1), T("ex", 2, "exclusive"), T("pk", 3, "exclusive", members = ["m1", "m2"]),
                                 T("m1", None, "exclusive", state = "packed", pack_id = "pk"), T("m2", None, "exclusive", state = "packed", pack_id = "pk"),
                                 T("cu", 4, judged = False), T("ca", 5), T("late", 6)]
            row = lambda n, c = "success": [{"databaseId": n, "status": "completed", "conclusion": c, "createdAt": "2099-01-01T00:00:00Z"}]  # noqa: E731
            rows = {"sh": row(1), "ex": row(2), "pk": row(3), "cu": row(4), "ca": row(5, "cancelled"), "late": row(6)}
            asked, notes = [], {1: [gate], 2: [said("INCONCLUSIVE", "no head", True)], 3: batch}
            q.run_annotations = lambda ids: asked.append(list(ids)) or {i: notes[i] for i in ids if i in notes}
            q.branch_runs = lambda branches: {b: rows[b] for b in branches}
            q.run_jobs = lambda r: [{"name": "GPU", "status": "completed", "conclusion": "success", "steps": [{"conclusion": "success"}]}]
            q.retry_cancels = lambda *a, **k: []
            q._rest_latest_run = lambda *a: None

            def shown(fn, *a):
                out = io.StringIO()
                with redirect_stdout(out), redirect_stderr(out):
                    rc = fn(*a)
                return rc, out.getvalue()
            tick = lambda: q.tick(4, probe = lambda: (True, ""))  # noqa: E731
            shown(tick)
            with q.locked_state() as st:
                got = {t["id"]: t.get("verdict") for t in st["tickets"]}
            check("every kind of ticket has its verdict", got == {"sh": "INCONCLUSIVE", "ex": "INCONCLUSIVE (diagnostic run)", "pk": "no verdict",
                  "m1": "REGRESSION", "m2": "no verdict", "cu": "no verdict", "ca": "no verdict", "late": None}, str(got))
            check("one query, without the custom and the cancelled run", asked == [[1, 2, 3, 6]], str(asked))
            rc, text = shown(q.cmd_status, None)
            check("status shows it", "success run=1 linux sh  INCONCLUSIVE: gate failed: base ran (rc=2)" in text
                  and "success run=4 linux cu  no verdict: custom workflow" in text and "late  verdict not read yet" in text, text)
            q.probe_actions = lambda: (True, "")
            rc, text = shown(q.wait_ticket, "sh", "sh", "done")
            check("wait shows it and exits by GitHub's result", rc == 0 and "sh: success run=1 verdict: INCONCLUSIVE: gate failed" in text, text)
            for _ in range(4):
                shown(tick)
            check("a read run is not read again, an unanswered one three times in all", asked == [[1, 2, 3, 6]] + [[6]] * 2 + [[]] * (len(asked) - 3), str(asked))
            ev = [json.loads(x) for x in (Path(td) / "events.log").read_text(encoding = "utf-8").splitlines()]
            check("events.log has one line per ticket", sorted(e["branch"] for e in ev) == ["ca", "cu", "ex", "late", "m1", "m2", "pk", "sh"]
                  and next(e for e in ev if e["branch"] == "sh")["why"].startswith("gate failed: base ran"), str(ev))
        finally:
            os.environ.pop("AMD_CI_QUEUE_DIR") if env is None else os.environ.update(AMD_CI_QUEUE_DIR = env)


def main() -> int:
    print("AMD CI selftest")
    test_finished_runs_carry_their_verdict()
    test_one_owner_holds_at_most_half_while_others_wait()
    test_slots_kept_for_another_users_ticket()
    test_a_run_waiting_for_a_hosted_job_gives_its_slot_back()
    test_an_older_toolkit_copy_is_refused_at_submit()
    test_void_rule()
    test_added_tests_are_not_a_regression()
    test_probe_skips_tests_absent_at_a_state()
    test_probe_reads_the_summary_under_output_printed_after_it()
    test_a_broken_teardown_is_judged_and_a_relative_out_keeps_its_junit()
    test_inherited_test_methods_keep_their_collected_identity()
    test_hip_context_probe_keeps_an_observation_printed_over_at_exit()
    test_the_suite_ceiling_is_its_own_limit()
    test_hip_probe_counts_a_drm_client_once()
    test_hip_context_criteria_need_a_counter_that_can_see()
    test_lint_rules_fire()
    test_scaffold_rejects_subdir_prefixed_tests()
    test_bounds_are_stated_even_when_there_are_none()
    test_a_non_result_does_not_leave_the_job_green()
    test_fixture_failure_is_inconclusive_not_a_pass()
    test_fixture_metadata_is_not_mistaken_for_a_state()
    test_spoofed_devices_cannot_satisfy_multi_gpu()
    test_spoof_flag_targets_the_gpu_job()
    test_custom_probe_args_follow_the_separator()
    test_linux_gpu_step_hands_the_pytest_probe_its_tests()
    test_a_pytest_run_that_never_ran_is_not_a_pass()
    test_windows_is_reachable_but_docker_on_windows_is_not()
    test_windows_lint_rules_fire()
    test_scaffold_windows_emits_the_measured_selector()
    test_a_dead_label_is_an_error_not_a_wait()
    test_a_tuple_verdict_is_read_for_its_bool()
    test_a_verdict_can_be_redecided_without_the_probes()
    test_windows_arch_comes_from_the_video_controller()
    test_toolkit_text_io_names_its_encoding()
    test_nvidia_identity_reaches_the_vendor_branches()
    test_spoofed_vendor_cannot_satisfy_nvidia()
    test_spoof_nvidia_lands_before_differential_on_both_templates()
    test_a_dropped_clone_is_retried_from_scratch()
    test_scaffold_targets_another_repo_without_studio()
    test_states_follow_the_default_branch()
    test_merged_states_pick_the_commit_that_landed_the_pr()
    test_rocm_kpack_criteria_need_a_real_gpu_and_a_real_crash()
    test_shared_gpu_drops_the_group_and_declares_the_gap()
    test_scaffold_windows_rocm_torch_and_timeout()
    test_push_queue_repushes_an_unchanged_dir_as_a_new_commit()
    test_push_queue_frees_the_slots_of_finished_jobs()
    test_push_queue_never_evicts_its_own_and_requeues_evictions()
    test_push_queue_judges_the_gpu_job_not_the_run()
    test_patch_mode_renders_applies_and_refuses()
    test_push_queue_locks_through_a_read_only_lock_file()
    test_push_queue_finishes_orphans_and_leaves_others_tickets_alone()
    for fn in (test_push_queue_never_pushes_nothing_to_test, test_scaffold_patch_on_windows,
               test_crlf_checkouts_compare_byte_for_byte, test_extra_states_are_judged_on_what_they_ran,
               test_scaffold_keeps_files_it_did_not_ship, test_multi_target_scaffold_has_no_matrix_traps,
               test_setup_lint_rules, test_push_queue_groups_slots_chains_and_packs,
               test_base_arm_imports_the_base_tree, test_bf16_probe_is_judged_on_what_it_computed,
               test_batch_summary_fails_on_a_missing_target, test_review_1118_fixes,
               test_import_audit_sees_the_probes_real_imports, test_review_1118_round2,
               test_audit_hook_survives_os_exit_and_chains_once, test_review_1118_final,
               test_transcript_fixes_1205, test_transcript_fixes_1205b, test_transcript_fixes_1206,
               test_cancel_403_is_final, test_scan_1208_fixes, test_scan_1209_fixes,
               test_scan_1210_fixes, test_scan_1211_fixes, test_scan_1212_fixes, test_scan_1212_windows_leg, test_scan_1213_fixes,
               test_scan_1214_fixes, test_shared_turns_and_control_jobs,
               test_packs_count_measured_minutes,
               test_host_cache_root_persists_and_never_holds_a_token,
               test_host_cache_torch_venv_builds_once_then_clones,
               test_lint_requires_the_host_cache_for_torch_installs,
               test_states_clone_borrows_the_host_cache_mirror):
        _guarded(fn)
    print()
    if FAILURES:
        print(f"{len(FAILURES)} failure(s):")
        for f in FAILURES:
            print(f"  - {f}")
        return 1
    print("all self-tests passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
