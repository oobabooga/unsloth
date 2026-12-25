"""srv_run.py STACKS_FILE run.py ARGS: Studio's own server, with the stacks of all threads written every 40 s."""
import faulthandler, importlib.abc, os, runpy, sys, time


class Hold(importlib.abc.MetaPathFinder):
    """Holds the first import of bitsandbytes back, as a slower disk would."""
    def find_spec(self, name, path = None, target = None):
        if name == "bitsandbytes" and self in sys.meta_path: sys.meta_path.remove(self); time.sleep(float(os.environ["R24RH_HOLD_S"]))


def meet():
    """Make the two events meet that otherwise meet only on some computers: the build threads wait at their first rotation
    table until bitsandbytes' library is about to load, and that load waits until a build thread is there (6 s at most
    each). R24RH_LATE_MS lets the build threads go on that much later (below 0: the library load). Only waits are added to Studio's code."""
    import ctypes, importlib.util, threading
    there, near = threading.Event(), threading.Event(); real = ctypes.LibraryLoader.LoadLibrary; late = float(os.environ.get("R24RH_LATE_MS") or 0) / 1000

    def load(self, name):
        if "libbitsandbytes" in str(name):
            ctypes.LibraryLoader.LoadLibrary = real; print("MEET", there.wait(6), flush = True); near.set(); time.sleep(max(0, -late))
        return real(self, name)
    ctypes.LibraryLoader.LoadLibrary = load

    class Table(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path = None, target = None):
            if name != "core.inference.diffusion_convrot": return None
            sys.meta_path.remove(self); spec = importlib.util.find_spec(name); run = spec.loader.exec_module

            def exec_module(module):
                run(module); table = module.build_convrot_hadamard

                def build_convrot_hadamard(*a, **k):
                    if threading.current_thread().name.startswith("unsloth-rdna-build") and not near.is_set():
                        there.set(); near.wait(6); time.sleep(max(0, late))
                    return table(*a, **k)
                module.build_convrot_hadamard = build_convrot_hadamard
            spec.loader.exec_module = exec_module
            return spec
    sys.meta_path.insert(0, Table())


if __name__ == "__main__":
    if os.environ.get("R24RH_MEET") == "1": meet()
    faulthandler.dump_traceback_later(40, repeat = True, file = open(sys.argv[1], "w"))
    if float(os.environ.get("R24RH_HOLD_S") or 0): sys.meta_path.insert(0, Hold())
    sys.argv = sys.argv[2:]; sys.path[0] = os.path.dirname(os.path.abspath(sys.argv[0])); runpy.run_path(sys.argv[0], run_name = "__main__")
