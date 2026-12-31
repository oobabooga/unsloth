"""Launch stand-ins for the packaged Claude Desktop on real Windows through this checkout's open_app()."""
import argparse, json, os, shutil, subprocess, sys, tempfile, time
from pathlib import Path

SRC = r'''
using System; using System.Diagnostics; using System.IO; using System.Threading;
class P { static int Main() {
  string me = AppDomain.CurrentDomain.BaseDirectory;
  string root = Environment.GetEnvironmentVariable("FAKE_ROOT");
  string mode = Environment.GetEnvironmentVariable("FAKE_MODE");
  if (Process.GetCurrentProcess().ProcessName == "claude") {
    Thread.Sleep(mode == "crash" ? 300 : 60000); return 0; }
  File.WriteAllText(Path.Combine(root, "alias_ran.txt"),
    Environment.GetEnvironmentVariable("CLAUDE_CODE_MAX_CONTEXT_TOKENS"));
  if (mode == "reject") return 1;
  if (mode == "slow") Thread.Sleep(6000);
  var i = new ProcessStartInfo(Path.Combine(root, "WindowsApps", "Claude_9", "app", "claude.exe"));
  i.UseShellExecute = false; Process.Start(i); return 0; } }
'''

ap = argparse.ArgumentParser()
ap.add_argument("--state", required=True); ap.add_argument("--checkout", required=True, type=Path)
ap.add_argument("--out", required=True, type=Path)
a = ap.parse_args()
sys.path.insert(0, str(a.checkout / "studio" / "backend"))
from utils import claude_desktop as d

obs = {"state": a.state, "module": d.__file__, "platform": sys.platform, "cells": {}}
root = Path(tempfile.mkdtemp(prefix="cl aude&", dir=os.environ.get("RUNNER_TEMP")))
os.environ["LOCALAPPDATA"] = str(root / "Local"); os.environ["FAKE_ROOT"] = str(root)
alias = root / "Local/Microsoft/WindowsApps/Claude_pzs8sxrjxfjjc/claude-desktop.exe"
app = root / "WindowsApps/Claude_9/app/claude.exe"
for p in (alias, app): p.parent.mkdir(parents=True)
(root / "p.cs").write_text(SRC, encoding="utf-8")
os.environ["CS"] = str(root / "p.cs"); os.environ["EXE"] = str(alias)
c = subprocess.run(["powershell", "-NoProfile", "-Command",
    "Add-Type -TypeDefinition (Get-Content -Raw -LiteralPath $env:CS) -OutputAssembly $env:EXE -OutputType ConsoleApplication"],
    capture_output=True, text=True)
obs["compile"] = [alias.is_file(), c.stderr[-600:]]
if alias.is_file():
    shutil.copy(alias, app)
    real = d.pids
    for mode in ("ok", "slow", "crash", "reject", "flaky"):
        os.environ["FAKE_MODE"] = mode
        ran = root / "alias_ran.txt"; ran.unlink(missing_ok=True)
        n = [0]
        def pids(*args, **kw):
            n[0] += 1
            if mode == "flaky" and n[0] == 1: raise OSError("injected")
            return real(*args, **kw)
        d.pids = pids
        t = time.monotonic()
        try: d.open_app(131072); err = None
        except OSError as e: err = str(e)
        took = round(time.monotonic() - t, 2)
        for _ in range(40):
            if ran.is_file(): break
            time.sleep(.25)
        if mode == "crash": time.sleep(1)
        alive = real()
        if mode == "slow" and not alive: time.sleep(8); alive = real()
        obs["cells"][mode] = {"error": err, "seconds": took, "checks": n[0], "alive": len(alive),
                              "window": ran.read_text() if ran.is_file() else None}
        for pid in alive: subprocess.run(["taskkill", "/F", "/PID", str(pid)], capture_output=True)
        time.sleep(1)
a.out.write_text(json.dumps(obs, indent=2), encoding="utf-8")
print(json.dumps(obs, indent=2))
