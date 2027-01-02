"""child.py BACKEND OUT HOW: one Studio start of the card check. HOW = real | die | raise, +expired, +bare (without the guard)."""
import json, os, sys, time, traceback
from pathlib import Path
B, O, HOW = sys.argv[1], Path(sys.argv[2]), sys.argv[3].split("+")
sys.path.insert(0, B)
R = {"how": HOW}
def save(): O.write_text(json.dumps(R, indent=1, default=str), encoding="utf-8")
try:
    import unsloth, torch
    from core.inference import diffusion_int8_attention as I, diffusion_int8_attention_dispatch as D, diffusion_int8_attention_triton as T
    D.ROCM_AUTO_DITS.pop(("gfx1151", "win32"), None)
    D.ROCM_WINDOWS_CARD_ARCHS = D.ROCM_WINDOWS_CARD_ARCHS | {"gfx1151"}
    R.update(platform=sys.platform, arch=I._gfx_arch(0), torch=torch.__version__, row=sorted(D.rocm_auto_dits(0)), launches=0)
    real = T._int8_attention
    def launch(*a, **k):
        if not getattr(T.BUILD, "on", False):
            R["launches"] += 1
            if "die" in HOW:
                real(*a, **k)
                save(); os._exit(41)
            if "raise" in HOW: raise RuntimeError("device lost")
        return real(*a, **k)
    T._int8_attention = launch
    if "expired" in HOW:
        now = time.time; time.time = lambda: now() + 8 * 86400
    store, card = I.persisted(), I.card_name(0)
    R["store_usable"] = store._slot(card) is not None
    R["marks_before"] = {k: v for k, v in store._slot(card)[2].items() if "started" in k}
    fn = D._checked_floor if "bare" in HOW else D._card_floor
    t = time.perf_counter()
    found, floor = fn(torch.device("cuda", 0), torch.bfloat16, 32, 128, D._incumbent_call(D.original_dispatch(), "native"), "dispatch:native", False, False)
    R.update(seconds=round(time.perf_counter() - t, 2), floor=floor, found={k: str(v)[:300] for k, v in found.items()})
    R["marks_after"] = {k: v for k, v in store._slot(card)[2].items() if "started" in k}
except Exception: R["error"] = traceback.format_exc()[-2500:]
save(); os._exit(0)
