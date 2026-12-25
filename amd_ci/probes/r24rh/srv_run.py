"""srv_run.py STACKS_FILE run.py ARGS: Studio's own server, with the stacks of all threads written every 40 s."""
import faulthandler, runpy, sys, os
if __name__ == "__main__":
    faulthandler.dump_traceback_later(40, repeat = True, file = open(sys.argv[1], "w"))
    sys.argv = sys.argv[2:]; sys.path[0] = os.path.dirname(os.path.abspath(sys.argv[0])); runpy.run_path(sys.argv[0], run_name = "__main__")
