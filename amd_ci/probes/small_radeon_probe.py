"""Time and answer of small_windows_radeon_pc() on a real Windows Radeon chip without PyTorch, RAM spoofed to 16 GB."""
import argparse, json, statistics, sys, time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--state", required=True)
ap.add_argument("--checkout", required=True, type=Path)
ap.add_argument("--out", required=True, type=Path)
a, _ = ap.parse_known_args()
obs = {"state": a.state, "platform": sys.platform}


def ms(fn):
    t = time.perf_counter()
    r = fn()
    return r, round((time.perf_counter() - t) * 1000, 3)


def many(fn, n=30):
    s = [ms(fn)[1] for _ in range(n)]
    return {"median_ms": statistics.median(s), "max_ms": max(s)}


try:
    sys.path.insert(0, str(a.checkout / "studio" / "backend"))
    from core.inference import diffusion_memory as dm, torch_free, diffusion_families as df
    from utils.hardware import hardware as hw

    obs["file"] = dm.__file__
    obs["torch_absent"] = torch_free.torch_absent()
    obs["real_ram_mib"] = dm._system_memory_mib()[0]
    real = hw._windows_amd_adapter_records_or_none
    obs["amd_rows"] = [str(r) for r in (real() or {}).values()]
    obs["registry_read"] = many(real)
    obs["large_pc"], obs["large_pc_ms"] = ms(dm.small_windows_radeon_pc)
    dm._system_memory_mib = lambda: (15564, 11500)

    def small(*x, **k):
        rows = real(*x, **k)
        return rows and {i: {**r, "dedicated_memory_bytes": 512 << 20} for i, r in rows.items()}

    hw._windows_amd_adapter_records_or_none = small
    obs["first"], obs["first_ms"] = ms(dm.small_windows_radeon_pc)
    obs["again"] = many(dm.small_windows_radeon_pc)
    obs["encoder"] = df.sd_cpp_text_encoder_quant()
    obs["two_cards"] = None
    hw._windows_amd_adapter_records_or_none = lambda *x, **k: {1: {"name": "a"}, 2: {"name": "b"}}
    obs["two_cards"] = dm.small_windows_radeon_pc()
    obs["other_pc"] = many(dm.small_windows_radeon_pc)
except Exception as e:  # noqa: BLE001
    import traceback
    obs["error"] = traceback.format_exc()[-1500:]
a.out.write_text(json.dumps(obs, indent=2), encoding="utf-8")
