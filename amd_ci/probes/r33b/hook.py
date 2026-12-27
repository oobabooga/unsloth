"""hook.py run.py ARGS: Studio's own run.py; every clip prints the noise levels that its scheduler runs."""
import functools, os, runpy, sys, threading, time


def wrap():
    while True:
        m = sys.modules.get("diffusers.schedulers.scheduling_flow_match_euler_discrete")
        if hasattr(m, "FlowMatchEulerDiscreteScheduler"): break
        time.sleep(0.002)
    S = m.FlowMatchEulerDiscreteScheduler; f = S.set_timesteps
    @functools.wraps(f)  # the pipeline looks at the signature
    def set_timesteps(self, *a, **k):
        o = f(self, *a, **k); v = [round(float(s), 4) for s in self.sigmas]; print("LEVELS", len(v) - 1, "mu", k.get("mu"), "above 0.9:", sum(s > 0.9 for s in v[:-1]), "below 0.5:", sum(s < 0.5 for s in v[:-1]), v[:3], v[-4:], flush = True); return o
    S.set_timesteps = set_timesteps; print("LEVELS armed", flush = True)


if __name__ == "__main__":
    threading.Thread(target = wrap, daemon = True).start(); sys.argv = sys.argv[1:]; sys.path.insert(0, os.getcwd()); runpy.run_path(sys.argv[0], run_name = "__main__")
