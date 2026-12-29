import importlib.util
import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys

if importlib.util.find_spec("pytest") is None:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pytest<9.2", "pytest-asyncio", "pytest-timeout"], check=True)
root = Path(sys.argv[sys.argv.index("--checkout") + 1]) / "studio/backend"
source = Path(json.loads(os.environ["AMD_CI_STATE_CHECKOUTS"])["head"]) / "studio/backend"
tests = ["tests/test_audio_cpp_community_repos.py", "tests/test_audio_cpp_mixed_repo_switch.py"]
for rel in tests:
    if source != root:
        shutil.copyfile(source / rel, root / rel)
sys.argv.extend(["--tests", *tests])
runpy.run_path(str(Path(__file__).with_name("pytest_probe.py")), run_name="__main__")
