#!/usr/bin/env python3
"""Run a probe at every state and decide a verdict.

The separation that makes this reusable: a **probe** observes and never judges,
a **criteria** module judges and never observes. A probe that decides its own
pass condition is a probe that can be written to always pass.

The rule this whole file exists to enforce:

    In differential mode, if the base state does not exhibit the defect, the
    verdict is VOID. Not a pass. A green head leg with no demonstrated base
    failure shows only that the harness ran.

That is deliberately not a per-probe option. A reusable harness whose pass
criteria are negotiable becomes a green-tick generator, and the whole value of
this toolkit is that its results mean something.

Verdicts:
  CONFIRMED       base showed the defect, head does not
  VOID            base did not show the defect, so nothing can be concluded
  FIX_INCOMPLETE  base showed it, head did not fully clear it
                  (or another state, `merge`, did not: judged by the criteria's
                  state_is_fixed(name, obs) when defined, so a state that runs
                  less than the head is judged only on what it ran)
  NO_REGRESSION   regression mode: head is no worse than base
  REGRESSION      regression mode: head is worse than base
  INCONCLUSIVE    a non-vacuity gate failed
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from capability import TORCH_DERIVED, detect, untested_section  # noqa: E402


def _truth(value) -> bool:
    """A criterion may return a bool or a (bool, reason) pair; a pair is truthy
    whatever it carries, so unwrap it."""
    if isinstance(value, tuple):
        return bool(value[0])
    return bool(value)


def load_criteria(path: Path):
    spec = importlib.util.spec_from_file_location("amd_ci_criteria", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for required in ("MODE",):
        if not hasattr(mod, required):
            raise SystemExit(f"criteria module missing {required}")
    return mod


AUDIT_SITE = Path(__file__).resolve().parent / "audit_site"


def run_probe(probe: Path, state: str, checkout: str, out_dir: Path,
              python: str, extra: list[str], watched: list[str] | None = None,
              checkouts: dict[str, str] | None = None) -> dict:
    """Probes emit JSON to a FILE, never stdout.

    Importing an application module frequently prints a banner, and a probe that
    writes its result to stdout has that banner concatenated into its JSON. That
    cost a run once already.

    `watched` (the union of every state's top-level packages) is audited from inside every Python
    process the probe runs (lib/audit_site/sitecustomize.py); see judge_origins().
    """
    out = out_dir / f"obs_{state}.json"
    log = out_dir / f"probe_{state}.log"
    # A reused out-dir must never pair an earlier run's observation with this run's audit: a probe that
    # exits before writing then reads _missing_output, not the old file.
    out.unlink(missing_ok = True)
    cmd = [python, str(probe), "--state", state, "--checkout", checkout,
           "--out", str(out), *extra]
    watched = sorted(set(watched if watched is not None else top_level_packages(checkout)))
    audit = out_dir / f"import_audit_{state}"
    env = state_env(checkout, watched, audit)
    # Every state's checkout, by name: pytest_probe.py carries the head's copy of a PR-added test into a
    # base that has none of the selection (2026-12-08 pr22272: base collected 0, run INCONCLUSIVE).
    env["AMD_CI_STATE_CHECKOUTS"] = json.dumps(checkouts or {state: checkout})
    with open(log, "wb") as fh:
        proc = subprocess.Popen(cmd, stdout = fh, stderr = subprocess.STDOUT, env = env)
        probe_pid = proc.pid
        rc = proc.wait()
    obs: dict = {"_state": state, "_probe_rc": rc}
    if watched:
        records = read_audit(audit)
        # The probe's own record must be there: it proves the hook ran where the measurement started. Matched by
        # pid, or by the script it ran: on Windows a venv's python.exe is a launcher that starts the real
        # interpreter as a child, so the Popen pid is not the probe's.
        if records is not None and not any(r.get("pid") == probe_pid or _same_file((r.get("argv") or [""])[0], probe)
                                           for r in records):
            records = None
        obs.update(judge_origins(records, watched, checkout, state, checkouts or {state: checkout}))
    if out.is_file():
        try:
            obs.update(json.loads(out.read_text(encoding = "utf-8")))
        except Exception as e:  # noqa: BLE001
            obs["_parse_error"] = f"{type(e).__name__}: {e}"
    else:
        obs["_missing_output"] = True
    return obs


def state_env(checkout: str, watched: list[str] | None = None, audit: Path | None = None) -> dict:
    """The probe's environment: this state's checkout FIRST on PYTHONPATH (after the audit hook).

    Studio's `install.sh --local` (the Linux GPU job's setup) installs the HEAD worktree into the venv
    as an editable package. Without this, a base-arm probe that imports unsloth / unsloth_zoo / studio
    gets the head's code, and the comparison reads NO_REGRESSION (or VOID) for a change it never
    compared. PYTHONPATH entries precede site-packages and setuptools' editable finder, so the
    checkout wins; the audit then records, per process, what was really imported."""
    env = dict(os.environ)
    front = ([str(AUDIT_SITE)] if watched and audit else []) + [checkout]
    env["PYTHONPATH"] = os.pathsep.join(front + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
    env["AMD_CI_CHECKOUT"] = checkout
    if watched and audit:
        if audit.exists():
            shutil.rmtree(audit)
        audit.mkdir(parents = True)
        env["AMD_CI_AUDIT_DIR"] = str(audit.resolve())
        # For launchers that rebuild PYTHONPATH (diffusion_bench's Studio shim): put it back in front.
        env["AMD_CI_AUDIT_SITE"] = str(AUDIT_SITE)
        env["AMD_CI_AUDIT_PACKAGES"] = ",".join(watched)
    return env


def read_audit(audit: Path) -> list[dict] | None:
    """Every process record the hook wrote; None when there is none or one is unreadable."""
    recs = []
    try:
        files = sorted(audit.glob("*.json"))
    except OSError:
        return None
    for f in files:
        if f.name.endswith(".tmp"):
            continue
        try:
            r = json.loads(f.read_text(encoding = "utf-8"))
        except (OSError, ValueError):
            return None
        if not isinstance(r, dict) or not isinstance(r.get("origins"), dict):
            return None
        recs.append(r)
    return recs or None


def judge_origins(records: list[dict] | None, watched: list[str], checkout: str, state: str,
                  checkouts: dict[str, str]) -> dict:
    """`_import_origins` (package -> origins seen) and `_wrong_tree` / `_origin_check_failed`.

    Wrong: a package imported from another state's checkout; a package this checkout ships imported
    from anywhere else; a package only ANOTHER state ships imported at all (an editable or installed
    copy of the head's new package leaking into the base). No record at all = the audit failed, which
    vetoes the evidence like a wrong tree does."""
    if records is None:
        return {"_origin_check_failed": "no import-audit record from the probe's processes"}
    own = set(top_level_packages(checkout))
    others = [p for n, p in checkouts.items() if n != state]
    seen: dict[str, set[str]] = {}
    for r in records:
        for name, origin in r["origins"].items():
            if name in watched:
                # A record keeps every origin a process ever saw for the package (a list); older records
                # carry the last one only (a string).
                paths = origin if isinstance(origin, list) else [origin]
                seen.setdefault(name, set()).update(str(o) for o in paths)
    wrong = set()
    for name, origins in seen.items():
        for o in origins:
            if any(_under(o, p) for p in others) or (name in own and not _under(o, checkout)) or name not in own:
                wrong.add(name)
    out: dict = {"_import_origins": {k: sorted(v) for k, v in sorted(seen.items())}}
    if wrong:
        out["_wrong_tree"] = sorted(wrong)
    return out


def top_level_packages(checkout: str) -> list[str]:
    """Importable packages at the checkout root (unsloth/, unsloth_zoo/, studio/ ...)."""
    root = Path(checkout)
    try:
        return sorted(p.name for p in root.iterdir()
                      if p.is_dir() and p.name.isidentifier() and (p / "__init__.py").is_file())
    except OSError:
        return []


def _same_file(a: str, b) -> bool:
    try:
        return bool(a) and os.path.normcase(os.path.realpath(a)) == os.path.normcase(os.path.realpath(str(b)))
    except (OSError, ValueError):
        return False


def _under(path: str, root: str) -> bool:
    if not path or path.startswith("error:"):
        return False
    try:
        Path(path).resolve().relative_to(Path(root).resolve())
        return True
    except ValueError:
        return False


def start_fixture(path: Path, extra: list[str], out_dir: Path, python: str,
                  timeout: int) -> tuple[subprocess.Popen | None, dict]:
    """Start a process that must stay alive across every state's probe.

    A VRAM holder is the motivating case: the condition being measured is
    "another process is holding memory", and that has to be true for the base
    and head observations equally or they are not comparable.

    The fixture signals readiness with one JSON line containing
    `"status": "READY"`. Polling a log for a sentinel beats sleeping, because a
    fixed sleep either wastes time or races.
    """
    log = out_dir / "fixture.log"
    fh = open(log, "wb")
    proc = subprocess.Popen([python, str(path), *extra], stdout = fh, stderr = subprocess.STDOUT)
    info: dict = {"pid": proc.pid, "ready": False, "log": str(log)}
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc.poll() is not None:
            info["exited_early"] = proc.returncode
            break
        for line in log.read_text(encoding = "utf-8", errors = "replace").splitlines():
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                j = json.loads(line)
            except Exception:  # noqa: BLE001
                continue
            if j.get("status") == "READY":
                info.update(j)
                info["ready"] = True
                break
        if info["ready"]:
            break
        time.sleep(2)
    print(f"fixture ready={info['ready']} pid={proc.pid}", flush = True)
    return proc, info


def stop_fixture(proc: subprocess.Popen) -> None:
    """Stop by PID.

    Never `pkill -f <pattern>`: the pattern matches the shell that runs it, so
    the caller kills itself. That happened once and cost a debugging cycle.
    """
    if proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout = 20)
    except subprocess.TimeoutExpired:
        proc.kill()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--states", required = True, type = Path, help = "states.json from states.py")
    ap.add_argument("--probe", required = True, type = Path)
    ap.add_argument("--criteria", required = True, type = Path)
    ap.add_argument("--out-dir", required = True, type = Path)
    ap.add_argument("--python", default = sys.executable)
    ap.add_argument("--title", default = "")
    ap.add_argument("--fixture", type = Path, default = None,
                    help = "program started before probing and stopped after; must print one "
                           "JSON line containing \"status\": \"READY\" when it is up")
    ap.add_argument("--fixture-arg", action = "append", default = [])
    ap.add_argument("--fixture-timeout", type = int, default = 300)
    ap.add_argument("probe_args", nargs = argparse.REMAINDER)
    args = ap.parse_args()

    args.out_dir.mkdir(parents = True, exist_ok = True)
    # A retry into the same out-dir that stops early must not leave the previous run's verdict for
    # announce.py / batch_summary.py to read as this run's.
    for stale in ("verdict.json", "VERDICT.md", "observations.json"):
        (args.out_dir / stale).unlink(missing_ok = True)
    extra = [a for a in args.probe_args if a != "--"]
    states = json.loads(args.states.read_text(encoding = "utf-8"))
    crit = load_criteria(args.criteria)

    fixture = None
    fixture_info: dict = {}
    if args.fixture:
        fixture, fixture_info = start_fixture(
            args.fixture, args.fixture_arg, args.out_dir, args.python, args.fixture_timeout)
        if not fixture_info.get("ready"):
            # A differential measured against a fixture that never came up is
            # not a failing result, it is no result.
            (args.out_dir / "VERDICT.md").write_text(
                f"## {args.title}\n\n**INCONCLUSIVE** - the fixture never became ready, so the "
                f"condition being measured was never established.\n", encoding = "utf-8")
            print((args.out_dir / "VERDICT.md").read_text(encoding = "utf-8"))
            return 0

    obs: dict[str, dict] = {}
    stopped = None      # why the base arm already decides the run: the head arm is not started then
    informs = bool(getattr(crit, "DIAGNOSTIC", False)) or os.environ.get("AMD_CI_DIAGNOSTIC") == "1"
    hook = getattr(crit, "stop_before_head", None)
    # Audited in every state: a package only the head ships must not be importable in the base.
    watched = sorted({p for c in states["paths"].values() for p in top_level_packages(c)})
    try:
        for name, path in states["paths"].items():
            print(f"== probing {name}", flush = True)
            obs[name] = run_probe(args.probe, name, path, args.out_dir, args.python, extra,
                                  watched = watched, checkouts = states["paths"])
            if name == "base" and "head" not in obs and callable(hook) and not informs and (stopped := hook(obs[name])):
                print(f"== stopped before the head arm: {stopped}", flush = True)
                break
    finally:
        if fixture is not None:
            stop_fixture(fixture)
    if fixture_info:
        obs["_fixture"] = fixture_info
    (args.out_dir / "observations.json").write_text(json.dumps(obs, indent = 2), encoding = "utf-8")

    profile = detect(require_torch = False)
    lines: list[str] = [f"## {args.title or getattr(crit, 'TITLE', 'AMD CI differential')}", ""]
    short = {k: v[:9] for k, v in states.get("commits", {}).items()}
    lines.append("States: " + ", ".join(f"`{k}` {v}" for k, v in short.items()))
    lines.append("")

    # ---- non-vacuity gates run BEFORE any comparison is shown, so a failed gate
    # cannot be read past.
    # A state with no fresh, parseable observation is no evidence: say so before any criteria callback
    # reads it (a callback could otherwise judge an empty dict, or raise and leave no verdict at all).
    unusable = missing_observations(obs)
    gates = [] if unusable or stopped else list(getattr(crit, "gates", lambda o: [])(obs))
    if gates:
        lines += ["| gate | ok | evidence |", "|---|---|---|"]
        for name, ok, ev in gates:
            lines.append(f"| {name} | {'yes' if ok else 'NO'} | {ev} |")
        lines.append("")

    if stopped:
        verdict, why, table = "INCONCLUSIVE", f"stopped before the head arm: {stopped}", ""
    elif unusable:
        verdict, why, table = "INCONCLUSIVE", "no fresh observation for " + ", ".join(unusable), ""
    else:
        verdict, why = _decide(crit, obs, gates)
        table = getattr(crit, "table", lambda o: "")(obs) if verdict != "INCONCLUSIVE" else ""

    if verdict == "INCONCLUSIVE":
        lines.append(f"**INCONCLUSIVE** - {why}. The comparison is not "
                     "trustworthy, and widening tolerances to rescue it would be the easiest "
                     "way to fake this result.")
    else:
        if table:
            lines += [table, ""]
        lines.append(f"**{verdict}** - {why}")

    needed = list(getattr(crit, "NEEDS", []))
    gap = untested_section(profile, needed)
    lines += ["", gap]
    # "this host could answer everything the change needed" is rare, so say it
    # out loud rather than letting an under-declared NEEDS pass for coverage.
    if not profile.torch_detection and (set(needed) & TORCH_DERIVED):
        print("::warning::torch could not be imported, so every GPU capability reads False; "
              "the gaps below are undetermined, not observations about the hardware")
    if not [n for n in needed if not profile.capabilities.get(n, False)]:
        print(f"::warning::no capability gaps computed (NEEDS={needed or 'unset'}); "
              f"the report will not bound its own reach, so check NEEDS is complete")

    report = "\n".join(lines)
    (args.out_dir / "VERDICT.md").write_text(report, encoding = "utf-8")
    (args.out_dir / "verdict.json").write_text(json.dumps(
        {"verdict": verdict, "why": why, "mode": crit.MODE,
         # a criteria module (or scaffold.py --diagnostic) can say its run only informs: announce.py reads it
         "diagnostic": informs},
        indent = 2), encoding = "utf-8")
    print(report)
    return 0


def missing_observations(obs: dict) -> list[str]:
    """States whose probe wrote no observation file or an unparseable one (as `name` strings)."""
    return [f"`{n}`" for n, o in obs.items()
            if not n.startswith("_") and isinstance(o, dict) and (o.get("_missing_output") or o.get("_parse_error"))]


def _reason(value) -> str:
    return str(value[1]) if isinstance(value, tuple) and len(value) > 1 and value[1] else ""


def judge_extra_state(crit, name: str, o: dict) -> tuple[bool | None, str]:
    """(fixed, reason) for a state other than base / head (`merge`); fixed None = not judged.

    head_is_fixed() describes the head's FULL observation. A probe may run less at another state
    (the merge state commonly skips timing and training), and judging that with the head's rules
    reported "no kernel measurements" as FIX_INCOMPLETE. So, in order:
      1. the criteria's `state_is_fixed(name, obs)`, which judges only what that state runs;
      2. an observation listing `_skipped` parts (and no state_is_fixed): not judged, which makes the
         run INCONCLUSIVE (never CONFIRMED on a state nobody checked: a probe could otherwise hide a
         broken merge by listing what it skipped);
      3. otherwise head_is_fixed(), the probe ran the same thing there.
    """
    hook = getattr(crit, "state_is_fixed", None)
    if callable(hook):
        got = hook(name, o)
        return (None, _reason(got) or "state_is_fixed returned None") if got is None else (_truth(got), _reason(got))
    skipped = o.get("_skipped") if isinstance(o, dict) else None
    if skipped:
        parts = ", ".join(map(str, skipped)) if isinstance(skipped, (list, tuple)) else str(skipped)
        return None, f"the probe skipped {parts} there and the criteria define no state_is_fixed"
    got = crit.head_is_fixed(o)
    return _truth(got), _reason(got)


def failed_gates(gates: list) -> str:
    """The failed gates by name, the first with its evidence on one line: this text is the run's annotation, and
    "a gate failed" there sent every reader to the artifact."""
    bad = [(str(name), " ".join(str(ev or "").split())) for name, ok, ev in gates if not ok]
    name, ev = bad[0]
    text = f"gate failed: {name}" + (f" ({ev[:240]}{'...' if len(ev) > 240 else ''})" if ev else "")
    return text + (f"; also failed: {', '.join(n for n, _ in bad[1:6])}" if bad[1:] else "")


def _decide(crit, obs: dict, gates: list) -> tuple[str, str]:
    failed = [n for n, o in obs.items() if not n.startswith("_") and isinstance(o, dict) and o.get("_origin_check_failed")]
    if failed:
        return "INCONCLUSIVE", ("the import-origin audit produced no record for " + ", ".join(f"`{n}`" for n in failed)
                                + ", so nothing shows the state's probe imported its own tree")
    leaked = {n: o["_wrong_tree"] for n, o in obs.items()
              if not n.startswith("_") and isinstance(o, dict) and o.get("_wrong_tree")}
    if leaked:
        return "INCONCLUSIVE", ("a state imported another tree's code: " + "; ".join(
            f"`{n}` resolved {', '.join(v)} outside its checkout" for n, v in leaked.items())
            + ", so its observation is not of that state")
    if any(not ok for _, ok, _ in gates):
        return "INCONCLUSIVE", failed_gates(gates)

    base, head = obs.get("base"), obs.get("head")
    if base is None or head is None:
        return "VOID", "a required state is missing, so no comparison exists"

    if crit.MODE == "differential":
        shown = _truth(crit.base_shows_defect(base))
        if not shown:
            # The rule. Not overridable.
            return "VOID", (
                "the base state did not exhibit the defect, so this run did not reproduce "
                "the problem and cannot speak to whether the change fixes it")
        fixed = _truth(crit.head_is_fixed(head))
        if not fixed:
            return "FIX_INCOMPLETE", "the base reproduced the defect but the head did not clear it"
        # Underscore keys are harness metadata (fixtures), not states.
        extra = [n for n in obs if n not in ("base", "head") and not n.startswith("_")]
        failed, unjudged = [], []
        for n in extra:
            ok, reason = judge_extra_state(crit, n, obs[n])
            if ok is None:
                unjudged.append(f"`{n}` ({reason})")
            elif not ok:
                failed.append(f"`{n}`" + (f": {reason}" if reason else ""))
        if failed:
            return "FIX_INCOMPLETE", ("the head cleared the defect but another state did not: " + "; ".join(failed)
                                      + ". If that state deliberately runs less than the head, judge it with "
                                        "the criteria's state_is_fixed(name, obs), or list what it skipped in "
                                        "its observation's `_skipped`")
        if unjudged:
            return "INCONCLUSIVE", ("the head cleared the defect, but these states were not judged: "
                                    + ", ".join(unjudged) + ". Define the criteria's state_is_fixed(name, obs) "
                                    "to judge what such a state runs")
        return "CONFIRMED", "the defect reproduces at the base and is absent at the head"

    if crit.MODE == "regression":
        worse, detail = crit.head_is_worse(base, head)
        if worse:
            return "REGRESSION", detail
        return "NO_REGRESSION", detail or "head is no worse than base"

    return "VOID", f"unknown criteria mode {crit.MODE!r}"


if __name__ == "__main__":
    sys.exit(main())
