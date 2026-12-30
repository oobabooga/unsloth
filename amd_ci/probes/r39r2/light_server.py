"""Studio's own server (run.py) in an install without PyTorch, on a machine that reads like a PC with R22V_RAM MiB of RAM and a graphics chip with R22V_POOL MiB. The free RAM is the real one."""
import importlib.util, json, os, runpy, sys
POOL, RAM, MIB = int(os.environ.get("R22V_POOL") or 0), int(os.environ.get("R22V_RAM") or 0), 1 << 20


def small_ram():
    import psutil
    real = psutil.virtual_memory; psutil.virtual_memory = lambda: (lambda v: v._replace(total = min(v.total, RAM * MIB)))(real())


def patch(m):
    real = m._vulkan_card_row
    def row(binary):
        r = real(binary)
        if r and POOL: t = int(r.get("total_mib") or 0); used = max(0, t - int(r["free_mib"])); r = {**r, "total_mib": min(t, POOL) if t else POOL, "free_mib": max(1, min(int(r["free_mib"]), POOL - min(used, 1500)))}
        print("diffusion.plan light row", json.dumps(r, default = str)[:400], flush = True); return r
    m._vulkan_card_row = row; print("diffusion.plan light meter on", RAM, POOL, flush = True)


class Hook:
    def find_spec(self, name, path = None, target = None):
        if name != "core.inference.sd_cpp_backend": return None
        sys.meta_path.remove(self); spec = importlib.util.find_spec(name); run = spec.loader.exec_module
        def exec_module(module): run(module); patch(module)
        spec.loader.exec_module = exec_module; return spec


if __name__ == "__main__":
    if RAM: small_ram()
    sys.meta_path.insert(0, Hook()); sys.argv = sys.argv[1:]; sys.path.insert(0, os.getcwd()); runpy.run_path(sys.argv[0], run_name = "__main__")
