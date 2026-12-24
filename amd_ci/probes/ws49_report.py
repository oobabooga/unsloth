"""pytest plugin: one JSON line per test phase that matters, into $WS49_REPORT (written by the xdist controller, or the only process)."""
import json, os
def pytest_configure(config):
    config._ws49 = None if hasattr(config, "workerinput") else open(os.environ["WS49_REPORT"], "a", encoding="utf-8")
    global F; F = config._ws49
def pytest_runtest_logreport(report):
    if F is None or (report.when != "call" and report.outcome == "passed"): return
    out = "error" if report.failed and report.when != "call" else report.outcome
    if hasattr(report, "wasxfail"): out = "x" + out
    why = ""
    if out != "passed":
        why = str(report.longrepr[2]) if isinstance(report.longrepr, tuple) else str(report.longrepr or "")
    F.write(json.dumps([report.nodeid.replace("\\", "/"), out, round(report.duration, 2), why[-1800:]]) + "\n"); F.flush()
def pytest_collectreport(report):
    if F is not None and report.failed:
        F.write(json.dumps([report.nodeid.replace("\\", "/"), "collect-error", 0, str(report.longrepr)[-1800:]]) + "\n"); F.flush()
