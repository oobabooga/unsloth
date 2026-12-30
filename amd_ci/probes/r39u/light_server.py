"""Studio's own server (run.py) in an install without PyTorch, on a machine that reads like a PC with R22V_RAM MiB of RAM and a graphics chip with R22V_POOL MiB. The free RAM is the real one."""
import importlib.util, json, os, runpy, sys
POOL, RAM, MIB = int(os.environ.get("R22V_POOL") or 0), int(os.environ.get("R22V_RAM") or 0), 1 << 20


def small_ram():
    import psutil
    real = psutil.virtual_memory; psutil.virtual_memory = lambda: (lambda v: v._replace(total = min(v.total, RAM * MIB)))(real())


def patch(m):
    C = m.LlamaCppBackend; real = C._run_vulkan_probe
    def rows(binary = None):
        out = []
        for r in real(binary) or []:
            t = int(r.get("total_mib") or 0)
            if os.environ.get("R22V_ROW"): r = {**r, **dict(zip(("total_mib", "free_mib"), map(int, os.environ["R22V_ROW"].split(","))))}
            elif POOL: used = max(0, t - int(r["free_mib"])); r = {**r, "total_mib": min(t, POOL) if t else POOL, "free_mib": max(1, min(int(r["free_mib"]), POOL - min(used, 1500)))}
            out.append(r)
        print("diffusion.plan light rows", json.dumps(out, default = str)[:300], "held MiB", (m._windows_amd_others_bytes() or 0) >> 20, flush = True); return out
    import time; held = m._windows_amd_others_bytes
    def others(*a, **k):
        """What Studio reads as held on the chip: timed; R22V_HELD puts the cell's own value in its place."""
        t = time.perf_counter(); v = held(*a, **k); s = time.perf_counter() - t; w = os.environ.get("R22V_HELD"); print(f"diffusion.plan light held real {None if v is None else v >> 20} MiB in {s:.3f} s, told Studio {w or 'the same'}", flush = True); return int(w) * MIB if w else v
    m._windows_amd_others_bytes = others
    C._run_vulkan_probe = staticmethod(rows); print("diffusion.plan light meter on", RAM, POOL, flush = True)


def more_args(m):
    """R39U_MORE = further options for the engine's start line, last: they win."""
    C = m.SdCppServer; real = C.start
    def start(self, *a, extra_args = None, **k):
        x = [*(extra_args or []), *os.environ["R39U_MORE"].split()]; print("diffusion.plan light engine starts with", *x, flush = True); return real(self, *a, extra_args = x, **k)
    C.start = start


def smallchip(m):
    """The test library stands beside every engine that starts, so the engine sees a small graphics chip."""
    import shutil
    C = m.SdCppServer; real = C.start
    def start(self, *a, **k):
        to = os.path.join(os.path.dirname(str(self.binary)), "vulkan-1.dll"); shutil.copyfile(os.environ["R39U_SHIM"], to); print("diffusion.plan light small chip", to, os.environ.get("SMALLCHIP_MIB"), os.environ.get("SMALLCHIP_OTHERS_MIB"), k.get("extra_args"), flush = True); return real(self, *a, **k)
    C.start = start


def pieces(m):
    """R39U_PIECES = one or pieces: how Wan decodes, whatever Studio's rule says."""
    want = {} if os.environ["R39U_PIECES"] == "one" else {"decode_frames": 4, "decode_picture_tiles": True}
    def f(*a, **k): print("diffusion.plan light decode", os.environ["R39U_PIECES"], a[2:5], flush = True); return dict(want)
    m._decode_pieces = f


class Hook:
    def __init__(self, name, patch): self.name, self.patch = name, patch
    def find_spec(self, name, path = None, target = None):
        if name != self.name: return None
        sys.meta_path.remove(self); patch = self.patch; spec = importlib.util.find_spec(name); run = spec.loader.exec_module
        def exec_module(module): run(module); patch(module)
        spec.loader.exec_module = exec_module; return spec


if __name__ == "__main__":
    if RAM: small_ram()
    sys.meta_path.insert(0, Hook("core.inference.llama_cpp", patch)); os.environ.get("R39U_MORE") and sys.meta_path.insert(0, Hook("core.inference.sd_cpp_server", more_args)); os.environ.get("R39U_SHIM") and sys.meta_path.insert(0, Hook("core.inference.sd_cpp_server", smallchip)); os.environ.get("R39U_PIECES") and sys.meta_path.insert(0, Hook("core.inference.video_sd_cpp", pieces)); sys.argv = sys.argv[1:]; sys.path.insert(0, os.getcwd()); runpy.run_path(sys.argv[0], run_name = "__main__")
