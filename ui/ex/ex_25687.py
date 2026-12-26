import sys, tempfile
from pathlib import Path
from core.inference import mxc_policy, os_sandbox, tools

folder = tempfile.mkdtemp()
cmd = Path(folder, "cmd.exe"); cmd.touch()
mxc_policy._system_cmd = lambda: str(cmd)
mxc_policy._reject_grants_over_dacl_journal = lambda grants: None
sys.platform = "win32"  # only the request is built, so this runs on any system
plan = os_sandbox.ToolLaunchPlan(argv=("cmd", "/c", "dir"), workdir=folder, env={"PATH": ""}, execution_kind="terminal", timeout_seconds=300)
clock = mxc_policy.build_launch_request(plan)["config"]["process"]["timeout"]
print(f"Studio stops the call after 300 s, the sandbox after {clock / 1000:.0f} s")
