#!/usr/bin/env python3
"""Criteria for probes/vgn_probe.py correctness items (cdec_*, soft_*), shared GPU: engagement on head only, each arm
imports its own tree, finite output, head vs base decode PSNR over Studio's 40 dB VAE gate. No timing is judged."""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _vgn_common import gates, head_is_worse, table  # noqa: E402,F401

TITLE = "gfx1151: ROCm GroupNorm + SiLU VAE pass correctness (klein / Z-Image) + VAE softmax bitwise check"
MODE = "regression"
DIAGNOSTIC = True
NEEDS = ["gpu", "rocm", "nvidia", "windows"]
