"""Studio's own server (run.py) in an install without PyTorch. R44Y_CARD = "TOTAL,te" or "TOTAL": the graphics chip is read as a card with TOTAL MiB of its own; ",te" lets the free memory be read the way a real Radeon card's is, so the text encoder may run there."""
import importlib.util, os, runpy, sys
CARD = (os.environ.get("R44Y_CARD") or "").split(",")
RAM, POOL = (int(x) for x in (os.environ.get("R44Y_PC") or "0,0").split(","))  # a PC with 16 GB: its RAM and the chip's share; both are really held by the probe


def small_pc(m):
    import psutil
    real, ram = m._vulkan_card_row, psutil.virtual_memory; psutil.virtual_memory = lambda: (lambda v: v._replace(total = min(v.total, RAM << 20)))(ram())
    def row(binary, *a, **k):
        r = real(binary, *a, **k)
        if r: t = int(r.get("total_mib") or 0); used = max(0, t - int(r["free_mib"])); r = {**r, "total_mib": min(t, POOL) if t else POOL, "free_mib": max(1, min(int(r["free_mib"]), POOL - min(used, 1500)))}
        return r
    m._vulkan_card_row = row; print("r44y card on: PC", RAM, POOL, flush = True)


def patch(m):
    if RAM: return small_pc(m)
    if not CARD[0]: return
    total = int(CARD[0]); free = total - 800; real = m._vulkan_card_row
    def row(binary, *a, **k):
        r = real(binary, *a, **k)
        return {**r, "is_igpu": False, "total_mib": total, "free_mib": free} if r else r
    m._vulkan_card_row = row
    m._radeon_of_several_mib = lambda row: None; was = m._unmeasured_card_free_mib; mine = (free, total) if "te" in CARD else (None, None)
    m._unmeasured_card_free_mib = lambda klass, *a, **k: mine if klass == "vulkan" else was(klass, *a, **k)
    print("r44y card on", CARD, flush = True)


class Hook:
    def find_spec(self, name, path = None, target = None):
        if name != "core.inference.sd_cpp_backend": return None
        sys.meta_path.remove(self); spec = importlib.util.find_spec(name); run = spec.loader.exec_module
        def exec_module(module): run(module); patch(module)
        spec.loader.exec_module = exec_module; return spec


if __name__ == "__main__":
    sys.meta_path.insert(0, Hook()); sys.argv = sys.argv[1:]; sys.path.insert(0, os.getcwd()); runpy.run_path(sys.argv[0], run_name = "__main__")
