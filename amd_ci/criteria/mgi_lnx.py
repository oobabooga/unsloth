"""Criteria: Linux gfx1151 control for probes/mgi_probe.py. Raw free is not over-reported on Linux the way it is on
Windows, so nothing to reproduce; the head must read no more room than the base (trusted only caps, at the kernel
DRM figure) and every site must still produce a number."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mgi_common as C  # noqa: E402

TITLE = "gfx1151 Linux control: diffusion_memory free checks via trusted_mem_get_info"
MODE = "regression"
NEEDS = ["gpu", "rocm", "linux"]


def gates(obs):
    return C.gates(obs, "linux")


def head_is_worse(base, head):
    hs, bs = head.get("sites") or {}, base.get("sites") or {}
    keys = ("encode_available_mib", "live_reference_shortfall_mib", "unet_stream_free_mib")
    missing = [k for k in keys if hs.get(k) is None]
    if missing:
        return True, f"head site(s) unreadable: {missing}"
    if C.overcounts(head):
        return True, f"head encode_available_mib {C.room(head)} above honest room {head.get('honest_room_mib')}"
    return False, (f"encode_available base {bs.get('encode_available_mib')} head {hs.get('encode_available_mib')}, "
                   f"honest {head.get('honest_room_mib')}")


def table(obs):
    return C.table(obs)
