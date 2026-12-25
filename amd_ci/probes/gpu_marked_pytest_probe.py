#!/usr/bin/env python3
"""pytest_probe.py on the tests marked gpu, which the project's addopts deselect."""
import os
import runpy
from pathlib import Path

os.environ["PYTEST_ADDOPTS"] = "-m gpu"
runpy.run_path(str(Path(__file__).with_name("pytest_probe.py")), run_name = "__main__")
