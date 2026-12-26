#!/usr/bin/env python3
"""Criteria for probes/shared_limit_probe.py: a measurement, no verdict about a change."""
from __future__ import annotations
TITLE = "GPU memory Windows gives one process on an AMD integrated GPU"
MODE = "differential"
DIAGNOSTIC = True
NEEDS = ["gpu", "windows_rocm_wddm"]


def gates(obs):
    h = obs.get("head") or {}
    return [("the ladder finished", bool(h.get("done")), str(h.get("error") or h.get("limits")))]


def base_shows_defect(obs):
    return None


def state_is_fixed(name, obs):
    return None


def head_is_fixed(obs):
    return None
