"""Criteria: Windows gfx1151, diffusion_memory's generate-time free checks (probes/mgi_probe.py).

base_shows_defect: encode_available_mib (driver free + allocator cache) exceeds the card less what torch has allocated
by more than 256 MiB: raw mem_get_info's free reads near total on Windows HIP, so the cache is counted twice.
head_is_fixed: every site reads the trusted figure: encode_available within 256 MiB of that honest room, the UNet
stream check sees at most total - reserved, the live reference shortfall is positive for a need of the whole card,
and pin_denoiser_for_call keeps streaming weights the size of the card."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mgi_common as C  # noqa: E402

TITLE = "gfx1151 Windows: diffusion_memory free checks read trusted_mem_get_info, not raw mem_get_info"
MODE = "differential"
NEEDS = ["gpu", "rocm", "windows", "windows_rocm_wddm"]


def gates(obs):
    return C.gates(obs, "win")


def base_shows_defect(base):
    r, honest = C.room(base), base.get("honest_room_mib")
    return C.overcounts(base), f"encode_available_mib {r} vs honest room {honest}"


def head_is_fixed(head):
    s = head.get("sites") or {}
    total, reserved = head.get("raw", [0, 0])[1], head.get("reserved", 0)
    checks = {
        "helper present": bool(head.get("has_trusted_helper")),
        "encode room honest": C.room(head) is not None and not C.overcounts(head),
        "unet free <= total - reserved": s.get("unet_stream_free_mib") is not None
        and s["unet_stream_free_mib"] <= ((total - reserved) >> 20) + C.SLACK_MIB,
        "live shortfall > 0 for a whole-card need": (s.get("live_reference_shortfall_mib") or 0) > 0,
        "decode releases a shortfall": (s.get("release_for_decode_short_mib") or 0) > 0,
        "pin keeps streaming": any("keeps streaming" in str(x) for x in s.get("pin_denoiser_logs") or []),
    }
    bad = [k for k, v in checks.items() if not v]
    return not bad, ("all sites trusted" if not bad else "failed: " + ", ".join(bad))


def table(obs):
    return C.table(obs)
