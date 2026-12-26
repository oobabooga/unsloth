"""A 57,000-file trusted folder through the real settings store and the real terminal tool."""
import argparse, json, os, sys, tempfile, time, shutil
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument("--tree", "--checkout", dest="tree", default="."); ap.add_argument("--state"); ap.add_argument("--out", required=True)
ap.add_argument("--files", type=int, default=57000); a, _ = ap.parse_known_args()
backend = Path(a.tree).resolve() / "studio" / "backend"
sys.path.insert(0, str(backend))
root = Path(os.path.realpath(tempfile.mkdtemp(prefix="lf-", dir=os.environ.get("RUNNER_TEMP") or Path.home())))
os.environ.setdefault("UNSLOTH_STUDIO_HOME", str(root / "studio-home"))
Path(os.environ["UNSLOTH_STUDIO_HOME"]).mkdir(parents=True, exist_ok=True)
folder = root / "project"; chat = root / "chat"; chat.mkdir()
for d in range(a.files // 30):
    p = folder / f"pkg{d % 50}" / f"mod{d}"; p.mkdir(parents=True)
    for i in range(30): (p / f"file_{i}.txt").touch()
(folder / "run.py").write_text("print('RAN-FROM-TRUSTED')\n")
if os.name == "nt":
    import subprocess
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "structlog", "filelock", "psutil", "huggingface_hub", "httpx", "pydantic", "fastapi", "pyjwt"], check=False)
    d = Path(os.environ["UNSLOTH_STUDIO_HOME"]) / "mxc-runtime" / "windows-x86_64"
    r = subprocess.run([sys.executable, str(backend.parent / "install_mxc_prebuilt.py"), "--install-dir", str(d)], capture_output=True, text=True, encoding="utf-8", errors="replace")
    MXC = {"rc": r.returncode, "tail": (r.stdout + r.stderr)[-800:], "legacy": (d / "wxc-host-prep.exe").exists()}
    if MXC["legacy"] and os.environ.get("LF_PREPARE_HOST") == "1":
        r = subprocess.run([sys.executable, str(backend.parent / "install_mxc_prebuilt.py"), "--install-dir", str(d), "--prepare-host"], capture_output=True, text=True, encoding="utf-8", errors="replace")
        MXC["prep"] = [r.returncode, (r.stdout + r.stderr)[-500:]]
        os.environ["UNSLOTH_MXC_ALLOW_DACL_FALLBACK"] = "1"
        sys.path.insert(0, str(backend.parent))
        os.environ["UNSLOTH_MXC_PIN"] = subprocess.run([sys.executable, "-c", "import sys; sys.path.insert(0, r'%s'); from backend.core.inference import mxc_runtime; print(mxc_runtime.LEGACY_PIN.version)" % backend.parent], capture_output=True, text=True).stdout.strip().splitlines()[-1]
    os.environ["UNSLOTH_MXC_NATIVE_PACKAGE"] = str(d)
else: MXC = None
import logging; logging.disable(logging.INFO)
from core.inference import os_sandbox, tools
import core.inference.tool_path_approval as gate
from utils import trusted_tool_folders_settings as trusted
tools._get_workdir = lambda session_id=None: str(chat)
obs = {"import_from": os_sandbox.__file__, "platform": sys.platform, "mxc": MXC}
try:
    cap = os_sandbox.capability_snapshot(execution_kind="terminal")
    obs["sandbox_available"] = bool(cap.available); obs["capability"] = repr(cap)[:600]
except Exception as e: obs["sandbox_available"] = False; obs["capability"] = repr(e)[:300]
def save(label):
    t = time.perf_counter()
    try: trusted.set_trusted_tool_folders([str(folder)]); r = "saved"
    except ValueError as e: r = str(e)
    obs[f"save_{label}"] = {"result": r, "s": round(time.perf_counter() - t, 2)}
def call(label, cmd):
    gate.forget_silent_roots()
    asks = tools.is_high_risk_tool_call("terminal", {"command": cmd})
    t = time.perf_counter(); out = tools._bash_exec(cmd, session_id="lf")
    obs[f"call_{label}"] = {"asks": bool(asks), "out": str(out)[-400:], "s": round(time.perf_counter() - t, 2)}
call("no_folder_warmup", "echo hi"); call("no_folder", "echo hi")
save("large")
s = (folder / "run.py").as_posix(); py = "python" if os.name == "nt" else "python3"
for n in (1, 2, 3): call(f"run_{n}", f"{py} {s}")
call("write", f"echo x > {(folder / 'planted.txt').as_posix()}")
obs["planted_exists"] = (folder / "planted.txt").exists()
env = folder / "pkg3" / "mod3" / ".env"; env.write_text("KEY=SECRET-VALUE\n")
save("nested_env"); call("read_env", f"cat {env.as_posix()}")
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
Path(a.out).write_text(json.dumps(obs, indent=1), encoding="utf-8"); print(json.dumps(obs, indent=1))
shutil.rmtree(root, ignore_errors=True)
