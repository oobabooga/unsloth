# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""diffusion_bench shim, first on a stack's PYTHONPATH (budget.child_env): installs shim/dbench_hooks.py (simulated
total VRAM, parity dumps; inert without their env vars), then runs the sitecustomize this one shadows, if any."""

import os
import sys

if not getattr(sys, "_dbench_sitecustomize", False):
    sys._dbench_sitecustomize = True
    _here = os.path.dirname(os.path.abspath(__file__))
    try:
        if _here not in sys.path:
            sys.path.append(_here)
        import dbench_hooks

        dbench_hooks.install()
    except Exception:  # noqa: BLE001 - a broken shim must never stop the app
        pass
    _seen_self = False
    for _p in list(sys.path):
        _ap = os.path.abspath(_p or ".")
        if _ap == _here:
            _seen_self = True
            continue
        _cand = os.path.join(_ap, "sitecustomize.py")
        if _seen_self and os.path.isfile(_cand):
            with open(_cand) as _fh:
                exec(compile(_fh.read(), _cand, "exec"), {"__name__": "sitecustomize", "__file__": _cand})
            break

# h3w race experiment: engagement census of the Studio worker (inert without DBENCH_H3_STATS_TAG)
if os.environ.get("DBENCH_H3_STATS_TAG") and not getattr(sys, "_dbench_h3_stats", False):
    sys._dbench_h3_stats = True
    try:
        import json as _json
        import threading as _th
        import time as _time

        def _h3_stats_loop():
            work = os.environ.get("AMD_CI_WORK") or os.getcwd()
            outd = os.path.join(work, "out", "h3w")
            os.makedirs(outd, exist_ok = True)
            path = os.path.join(outd, f"stats_{os.environ['DBENCH_H3_STATS_TAG']}_{os.getpid()}.json")
            stamps = []
            wrapped = False
            last = None
            while True:
                _time.sleep(2)
                try:
                    tm = sys.modules.get("diffusers.models.transformers.transformer_minimax_h3")
                    cls = getattr(tm, "MiniMaxH3Transformer3DModel", None) if tm else None
                    if cls is not None and not wrapped:
                        orig = cls.forward

                        def fwd(self, *a, _orig = orig, **kw):
                            stamps.append(round(_time.time(), 3))
                            return _orig(self, *a, **kw)

                        cls.forward = fwd
                        wrapped = True
                    a = sys.modules.get("core.inference.video_minimax_h3_attn")
                    if a is None and not wrapped:
                        continue
                    rec = {"pid": os.getpid(), "t": round(_time.time(), 1), "wrapped_forward": wrapped,
                           "argv": sys.argv[:3],
                           "exact_start_stats": dict(getattr(a, "EXACT_START_STATS", {}) or {}) if a else None,
                           "races": {str(k): v for k, v in (getattr(a, "_GFX1151_VIDEO_RACES", {}) or {}).items()}
                           if a else None,
                           "win_env": os.environ.get("UNSLOTH_H3_VIDEO_GFX1151_WIN_RACE"),
                           "forward_stamps": stamps[-3000:]}
                    s = _json.dumps(rec)
                    if s != last:
                        with open(path + ".tmp", "w", encoding = "utf-8") as fh:
                            fh.write(s)
                        os.replace(path + ".tmp", path)
                        last = s
                except Exception:  # noqa: BLE001
                    pass

        _th.Thread(target = _h3_stats_loop, daemon = True, name = "dbench-h3-stats").start()
    except Exception:  # noqa: BLE001
        pass
