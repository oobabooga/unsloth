"""child.py BACKEND OUT MODE: FLUX.3 klein INT8 in Studio's own backend. off / on = INT8 attention by the switch; auto = by Studio's own check on the card (klein added to this chip's list); slow / wrong = the same with a kernel made six times slower, or wrong by a fifth."""
import hashlib, json, logging, os, sys, time, traceback
from pathlib import Path
B, O, MODE = sys.argv[1], Path(sys.argv[2]), sys.argv[3]; sys.path.insert(0, B); R = {"mode": MODE, "pics": [], "lines": []}
if MODE in ("off", "on"): os.environ["UNSLOTH_DIFFUSION_INT8_ATTENTION_KERNEL"] = "0" if MODE == "off" else "1"
def note(x):
    x = str(x)
    if "int8_attention" in x and len(R["lines"]) < 40: R["lines"].append(x[:600])
class H(logging.Handler):
    def emit(self, r):
        try: note(r.getMessage())
        except Exception: pass
try:
    logging.getLogger().addHandler(H()); logging.getLogger().setLevel(logging.INFO)
    import unsloth, torch
    from core.inference import diffusion as d, diffusion_int8_attention as I, diffusion_int8_attention_dispatch as D
    R.update(module=I.__file__, torch=torch.__version__, card=torch.cuda.get_device_name(0), arch=I._gfx_arch(0), platform=sys.platform, windows_cards=sorted(getattr(D, "ROCM_WINDOWS_CARD_ARCHS", ())), rows={a: sorted(D.rocm_arch_auto_dits(a)) for a in ("gfx1100", "gfx1200", "gfx1201", "gfx1151")})
    for n in ("info", "warning"):      # the backend may use its own logger: keep the lines either way
        old = getattr(d.logger, n); setattr(d.logger, n, lambda m, *a, _o=old, **k: (note(str(m) % a if a and "%" in str(m) else m), _o(m, *a, **k))[1])
    if MODE in ("auto", "slow", "wrong"): k = ("gfx1151", sys.platform); D.ROCM_AUTO_DITS[k] = D.ROCM_AUTO_DITS.get(k, frozenset()) | {"Flux3Transformer2DModel"}
    if MODE in ("slow", "wrong"):
        run = I._run; R["bent_calls"] = 0
        def bent(*a, **k):
            R["bent_calls"] += 1
            if MODE == "slow":
                for _ in range(5): run(*a, **k)
                return run(*a, **k)
            return run(*a, **k) * 1.2
        I._run = bent
    b = d.DiffusionBackend(); t = time.time(); b.begin_load("black-forest-labs/flux-3-image-klein", transformer_quant="int8")
    while not b.status().get("loaded"):
        if b._loading is not None and b._loading.error: raise RuntimeError(str(b._loading.error)[-1500:])
        if time.time() - t > 1500: raise TimeoutError(str(b.status())[:800])
        time.sleep(0.2)
    s = b._state; q = b.status(); R["load_s"] = round(time.time() - t, 1); R["status"] = {k: str(q.get(k))[:200] for k in ("family", "transformer_quant", "dtype", "offload_policy", "speed_mode", "attention_backend", "int8_attention")}
    for i in range(4):
        t = time.time(); im = b.generate(prompt="A cozy reading nook by a rain-streaked window, warm lamplight, a ginger cat asleep on a stack of old books", width=1024, height=1024, seed=1000, guidance=1.0, steps=8)["images"][0].convert("RGB"); R["pics"].append([hashlib.sha256(im.tobytes()).hexdigest()[:12], round(time.time() - t, 2)])
        if i == 3: im.save(O.with_suffix(".png"))
    R["engaged"] = I.engaged_count(b._state.pipe); R["routed"] = D.routed_count(b._state.pipe); R["verdicts"] = {str(k): {a: str(v)[:300] for a, v in f.items()} for k, f in I._VERDICTS.items()}
except Exception: R["error"] = traceback.format_exc()[-2500:]
O.write_text(json.dumps(R, indent=1, default=str), encoding="utf-8"); print(MODE, json.dumps({k: R.get(k) for k in ("error", "load_s", "pics", "engaged", "routed", "status", "verdicts", "bent_calls")}, default=str)[:2500], flush=True); os._exit(0)
