"""srv_run.py STACKS_FILE run.py ARGS: Studio's own server, with the stacks of all threads written every 40 s."""
import faulthandler, importlib.abc, os, runpy, sys, time


class Hold(importlib.abc.MetaPathFinder):
    """Holds the first import of bitsandbytes back, as a slower disk would."""
    def find_spec(self, name, path = None, target = None):
        if name == "bitsandbytes" and self in sys.meta_path: sys.meta_path.remove(self); time.sleep(float(os.environ["R24RH_HOLD_S"]))


def meet():
    """Let bitsandbytes' library load at the moment a build thread makes its first rotation table (waits 6 s for that at
    most): the meeting that otherwise depends on the speed of the computer. No code of Studio is changed."""
    import ctypes
    real = ctypes.LibraryLoader.LoadLibrary

    def load(self, name):
        if "libbitsandbytes" in str(name):
            ctypes.LibraryLoader.LoadLibrary = real; end = time.time() + 6; met = False
            while not met and time.time() < end:
                for f in sys._current_frames().values():
                    while f is not None and not met: met = f.f_code.co_name == "build_convrot_hadamard"; f = f.f_back
                met or time.sleep(0.0005)
            print("MEET", met, flush = True)
        return real(self, name)
    ctypes.LibraryLoader.LoadLibrary = load


if __name__ == "__main__":
    if os.environ.get("R24RH_MEET") == "1": meet()
    faulthandler.dump_traceback_later(40, repeat = True, file = open(sys.argv[1], "w"))
    if float(os.environ.get("R24RH_HOLD_S") or 0): sys.meta_path.insert(0, Hold())
    sys.argv = sys.argv[2:]; sys.path[0] = os.path.dirname(os.path.abspath(sys.argv[0])); runpy.run_path(sys.argv[0], run_name = "__main__")
