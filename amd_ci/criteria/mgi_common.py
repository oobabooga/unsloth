"""Shared helpers for mgi_win.py / mgi_lnx.py (judge probes/mgi_probe.py)."""

SLACK_MIB = 256


def gates(obs, platform):
    out = []
    for name in ("base", "head"):
        o = obs.get(name) or {}
        ck = str(o.get("_checkout") or o.get("checkout") or "").replace("\\", "/").lower()
        mf = str(o.get("module_file", "")).replace("\\", "/").lower()
        ok = bool(o.get("done")) and str(o.get("platform", "")).startswith(platform) and "gfx1151" in str(o.get("arch"))
        out.append((f"{name}: probe finished on {platform} gfx1151", ok,
                    f"done {o.get('done')} platform {o.get('platform')} arch {o.get('arch')} module {mf} "
                    f"errors {str(o.get('errors'))[-500:]} ck {ck}"))
    return out


def room(o):
    return (o.get("sites") or {}).get("encode_available_mib")


def overcounts(o):
    r, honest = room(o), o.get("honest_room_mib")
    return r is not None and honest is not None and r > honest + SLACK_MIB


def table(obs):
    rows = ["| state | raw free / total MiB | trusted free MiB | reserved / allocated MiB | honest room MiB | "
            "encode_available | live shortfall (need) | decode short | unet free | pin denoiser |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    for st in ("base", "head"):
        o = obs.get(st) or {}
        s = o.get("sites") or {}
        raw, tr = o.get("raw") or [0, 0], o.get("trusted") or [0, 0]
        pin = "keeps streaming" if any("keeps streaming" in str(x) for x in s.get("pin_denoiser_logs") or []) \
            else str(s.get("pin_denoiser_returned"))[:40]
        rows.append(f"| {st} | {raw[0] >> 20} / {raw[1] >> 20} | {tr[0] >> 20} | {o.get('reserved', 0) >> 20} / "
                    f"{o.get('allocated', 0) >> 20} | {o.get('honest_room_mib')} | {s.get('encode_available_mib')} | "
                    f"{s.get('live_reference_shortfall_mib')} ({s.get('need_mib')}) | "
                    f"{s.get('release_for_decode_short_mib')} | {s.get('unet_stream_free_mib')} | {pin} |")
    return "\n".join(rows)
