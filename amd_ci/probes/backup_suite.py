import importlib.util
import subprocess
import sys

from pytest_probe import main

if __name__ == "__main__":
    if sys.platform == "win32" and importlib.util.find_spec("pywintypes") is None:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pywin32"], check=True)
    if importlib.util.find_spec("pytest") is None:
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "pytest", "pytest-asyncio", "pytest-timeout"],
            check=True,
        )
    raise SystemExit(main())
