#!/usr/bin/env python3
"""Criteria for probes/vgn_probe.py timing items (sdec_*, soft_*, e2e_klein), exclusive GPU: the same gates as
vgn_correct.py; KEEP / KILL is read from the table (decode and render base vs head, A/A spread)."""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _vgn_common import gates, head_is_worse, table  # noqa: E402,F401

TITLE = "gfx1151: ROCm GroupNorm + SiLU VAE pass timing (klein decode + 1024 render, Z-Image decode) + softmax share"
MODE = "regression"
DIAGNOSTIC = True
NEEDS = ["gpu", "rocm", "exclusive_gpu", "nvidia", "windows"]
