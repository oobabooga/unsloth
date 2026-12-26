"""python runu.py run.py ARGS: Studio's own run.py; every LTX-2.5 render also logs its guidance, step times and torch memory peak."""
import json, runpy, sys, threading, time


def wrap(m):
    import torch
    real = m._render; gib = lambda v: round(v / 2**30, 3); gpu = torch.cuda.is_available()
    def _render(pipe, kwargs, **kw):
        x = {"guidance": kwargs.get("guidance_scale"), "steps": kwargs.get("num_inference_steps"), "size": [kwargs.get("width"), kwargs.get("height"), kwargs.get("num_frames")], "t": [], "rows": []}; step = kw.get("on_step")
        def on_step(p, i, *a, **k):
            x["t"].append(round(time.perf_counter(), 3))
            x.update(cfg = bool(p.do_classifier_free_guidance), audio = p.audio_guidance_scale, stg = p.stg_scale, modality = p.modality_scale)
            if gpu: x["denoise_peak_gib"] = gib(torch.cuda.max_memory_allocated()); x["denoise_reserved_gib"] = gib(torch.cuda.max_memory_reserved())
            return step(p, i, *a, **k) if step else k.get("callback_kwargs", a[-1] if a else {})
        kw["on_step"] = on_step
        hook = pipe.transformer.register_forward_pre_hook(lambda _m, a, k: x["rows"].append(int((k["hidden_states"] if "hidden_states" in k else a[0]).shape[0])), with_kwargs = True)
        if gpu: torch.cuda.reset_peak_memory_stats()
        try: return real(pipe, kwargs, **kw)
        finally:
            hook.remove()
            if gpu: x["peak_gib"] = gib(torch.cuda.max_memory_allocated())
            print("R28X " + json.dumps(x), flush = True)
    m._render = _render; print("R28X wrapped", flush = True)


def watch():
    while True:
        m = sys.modules.get("core.inference.video_ltx25")
        if m is not None and hasattr(m, "_render") and not getattr(m.__spec__, "_initializing", False): return wrap(m)
        time.sleep(0.1)


if __name__ == "__main__":
    threading.Thread(target = watch, daemon = True).start()
    sys.argv = sys.argv[1:]; sys.path.insert(0, "."); runpy.run_path(sys.argv[0], run_name = "__main__")
