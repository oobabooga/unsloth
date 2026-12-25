"""srv_run.py STACKS_FILE run.py ARGS: Studio's own server, with the stacks of all threads written every 40 s."""
import faulthandler, importlib.abc, os, runpy, sys, time


class Hold(importlib.abc.MetaPathFinder):
    """Holds the first import of bitsandbytes back, as a slower disk would."""
    def find_spec(self, name, path = None, target = None):
        if name == "bitsandbytes" and self in sys.meta_path: sys.meta_path.remove(self); time.sleep(float(os.environ["R24RH_HOLD_S"]))


if __name__ == "__main__":
    faulthandler.dump_traceback_later(40, repeat = True, file = open(sys.argv[1], "w"))
    if float(os.environ.get("R24RH_HOLD_S") or 0): sys.meta_path.insert(0, Hold())
    sys.argv = sys.argv[2:]; sys.path[0] = os.path.dirname(os.path.abspath(sys.argv[0])); runpy.run_path(sys.argv[0], run_name = "__main__")
