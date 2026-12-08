"""pytest plugin (loaded with -p by fx1_qsa_doc_flex_probe.py): per test, the change of the zoo's
QWEN4_QSA_DOC_FLEX_STATS, the _DOC_FLEX_FAILED latch, and what each assert_close / cosine_similarity saw.
Records only; never changes a result. Writes JSON to $FX1_QSA_STATS_OUT at session end."""

import json
import os
import sys

import pytest

_REC = {}
_CUR = {"id": None}


def _zoo():
    return sys.modules.get("unsloth_zoo.temporary_patches.qwen4_exp")


def pytest_configure(config):
    import torch
    orig_close = torch.testing.assert_close
    orig_cos = torch.nn.functional.cosine_similarity

    def assert_close(actual, expected, *a, **k):
        try:
            if _CUR["id"] and torch.is_tensor(actual) and torch.is_tensor(expected) and actual.shape == expected.shape:
                d = (actual.detach().float() - expected.detach().float()).abs()
                _REC.setdefault(_CUR["id"], {}).setdefault("assert_close_max_abs", []).append(float(d.max()) if d.numel() else 0.0)
        except Exception:
            pass
        return orig_close(actual, expected, *a, **k)

    def cosine_similarity(*a, **k):
        out = orig_cos(*a, **k)
        try:
            if _CUR["id"] and out.numel() == 1:
                _REC.setdefault(_CUR["id"], {}).setdefault("cosine", []).append(float(out))
        except Exception:
            pass
        return out

    torch.testing.assert_close = assert_close
    torch.nn.functional.cosine_similarity = cosine_similarity


@pytest.hookimpl(tryfirst = True)
def pytest_runtest_setup(item):
    _CUR["id"] = item.nodeid
    z = _zoo()
    rec = _REC.setdefault(item.nodeid, {})
    rec["stats_before"] = dict(getattr(z, "QWEN4_QSA_DOC_FLEX_STATS", {}) or {}) if z else None


@pytest.hookimpl(tryfirst = True)
def pytest_runtest_teardown(item):
    z = _zoo()
    rec = _REC.setdefault(item.nodeid, {})
    after = dict(getattr(z, "QWEN4_QSA_DOC_FLEX_STATS", {}) or {}) if z else None
    rec["stats_after"] = after
    before = rec.get("stats_before") or {}
    if after is not None:
        rec["stats_delta"] = {k: v - before.get(k, 0) for k, v in after.items()}
    rec["failed_latch"] = {str(k): v for k, v in (getattr(z, "_DOC_FLEX_FAILED", {}) or {}).items()} if z else None
    _CUR["id"] = None


def pytest_sessionfinish(session, exitstatus):
    path = os.environ.get("FX1_QSA_STATS_OUT")
    if path:
        with open(path, "w", encoding = "utf-8") as fh:
            json.dump(_REC, fh, indent = 2, default = str)
