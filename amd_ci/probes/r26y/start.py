"""One start of Studio's INT8 attention check (no model): LTX-2.5's shape through the route's own check and race, then MiniMax-H3 video's check and race. Prints one JSON line."""
import json, os, sys, time, types
os.environ["UNSLOTH_IS_PRESENT"] = "1"; sys.path.insert(0, os.getcwd())
import torch
from core.inference import diffusion_int8_attention as I, diffusion_int8_attention_dispatch as D, video_minimax_h3_attn as H, diffusion_attention as A, diffusion_probe_cache as pc
x = torch.randn(2048, 2048, device = "cuda", dtype = torch.bfloat16); (x @ x).sum().item(); dev, bf = torch.device("cuda", 0), torch.bfloat16
asked = []; check = I._check; I._check = lambda *a, **k: asked.append("check") or check(*a, **k); race = I._race_ms; I._race_ms = lambda *a, **k: asked.append("race") or race(*a, **k)
r = {"arch": I._gfx_arch(0), "torch": torch.__version__, "fingerprint": pc.fingerprint("cuda:0") is not None}
D.install_dispatch_route(); I.int8_attention_op(); original = D.original_dispatch()
t = time.perf_counter(); r["digest_s"] = None
ns = I.persisted(); ns._source_digest(); r["digest_s"] = round(time.perf_counter() - t, 3)
found, floor = D._card_floor(dev, bf, 32, 128, lambda q, k, v: original(q, k, v, backend = "native"), "dispatch:native", False, False)
r["ltx_s"] = round(time.perf_counter() - t, 2); r["ltx_asked"] = list(asked); r["ltx"] = {"ok": found.get("ok"), "persisted": bool(found.get("persisted")), "floor": floor, "ms": found.get("ms"), "settled": found.get("settled")}; asked.clear()
A.install_rocm_contiguous_kv(types.SimpleNamespace(device = "cuda", torch_device = "cuda:0", backend = "rocm", dtype = bf)); t = time.perf_counter()
with torch.no_grad():
    c = I.verdict(dev, bf, 56, 128, timed = False, impl_only = "triton"); key = (0, False, None) + H._video_race_layout(0); ms = H._stored_video_race(key, bf, False); r["h3_stored"] = ms is not None
    if ms is None:
        q, k, v = I.probe_inputs(dev, bf, H._GFX1151_VIDEO_ROWS, 56, 128); ms, steady = H._video_race_ms({"native": lambda: H._video_dispatch(q, k, v, None), "int8": lambda: I.int8_attention(q, k, v)})
        r["h3_put"] = bool(steady and pc.race_clear(ms["int8"], H._video_race_limit(ms, False)) and H._VIDEO_RACE_STORE.put(0, H._video_race_slot(key, bf), ms))
r["h3_s"] = round(time.perf_counter() - t, 2); r["h3_asked"] = list(asked); r["h3"] = {"ok": c.get("ok"), "persisted": bool(c.get("persisted")), "ms": ms}
print("START " + json.dumps(r), flush = True)
