"""hook.py run.py ARGS: Studio's own run.py; every pipeline call prints its size and steps, its noise levels, and every denoiser call its tokens, rows and whether the LoRA is on."""
import functools, os, runpy, sys, threading, time


def on(dit):
    q = dit.transformer_blocks[0].attn1.to_q; q = q if hasattr(q, "lora_B") else next((m for m in q.modules() if hasattr(m, "lora_B")), None)
    return None if q is None else not q.disable_adapters


def wrap():
    while True:
        m, p = sys.modules.get("diffusers.schedulers.scheduling_flow_match_euler_discrete"), sys.modules.get("diffusers.pipelines.ltx2.pipeline_ltx2")
        if hasattr(m, "FlowMatchEulerDiscreteScheduler") and hasattr(p, "LTX2Pipeline"): break
        time.sleep(0.002)
    S, f = m.FlowMatchEulerDiscreteScheduler, m.FlowMatchEulerDiscreteScheduler.set_timesteps; P, g = p.LTX2Pipeline, p.LTX2Pipeline.__call__
    @functools.wraps(f)  # the pipeline looks at the signature
    def set_timesteps(self, *a, **k):
        o = f(self, *a, **k); v = [round(float(s), 4) for s in self.sigmas]; print("LEVELS", len(v) - 1, "mu", k.get("mu"), v[:3], v[-4:], flush = True); return o
    @functools.wraps(g)
    def call(self, *a, **k):
        t = time.time(); n = [0]
        def note(_m, _a, kw):
            n[0] += 1; h = kw.get("hidden_states"); print("FWD", n[0], "rows", h.shape[0], "tokens", h.shape[1], "lora", on(self.transformer), "at", round(time.time() - t, 1), flush = True)
        r = self.transformer.register_forward_pre_hook(note, with_kwargs = True); print("PASS", k.get("width"), k.get("height"), "steps", k.get("num_inference_steps"), "sigmas", k.get("sigmas"), "guidance", k.get("guidance_scale"), flush = True)
        try: return g(self, *a, **k)
        finally: r.remove(); print("PASSEND", round(time.time() - t, 1), "s", flush = True)
    S.set_timesteps = set_timesteps; P.__call__ = call; print("LEVELS armed", flush = True)


if __name__ == "__main__":
    threading.Thread(target = wrap, daemon = True).start(); sys.argv = sys.argv[1:]; sys.path.insert(0, os.getcwd()); runpy.run_path(sys.argv[0], run_name = "__main__")
