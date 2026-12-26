import importlib.util
import subprocess
import sys

from pytest_probe import main

if __name__ == "__main__":
    if importlib.util.find_spec("pytest") is None:
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "pytest", "pytest-asyncio", "pytest-timeout"],
            check=True,
        )
    raise SystemExit(main())
