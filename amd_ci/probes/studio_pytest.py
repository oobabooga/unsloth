import importlib.util
import shutil
from pathlib import Path
import runpy
import subprocess
import sys

if importlib.util.find_spec("pytest") is None:
    if importlib.util.find_spec("pip") is not None:
        installer = [sys.executable, "-m", "pip", "install"]
    elif shutil.which("uv"):
        installer = ["uv", "pip", "install", "--python", sys.executable]
    else:
        installer = [sys.executable, "-m", "ensurepip"]
        subprocess.run(installer, check=True)
        installer = [sys.executable, "-m", "pip", "install"]
    subprocess.run([*installer,"pytest","pytest-asyncio","pytest-timeout"], check=True)
runpy.run_path(str(Path(__file__).with_name("pytest_probe.py")),run_name="__main__")
