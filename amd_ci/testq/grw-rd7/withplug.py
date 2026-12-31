# withplug.py PLUGINS(comma) SCRIPT args... : imports the plugins, then runs the script; what the plugins write at exit is written although the scripts end with os._exit
import atexit, os, runpy, sys; sys.path.insert(0, __file__.rsplit("/", 1)[0]); leave = os._exit
def _exit(code): atexit._run_exitfuncs(); sys.stdout.flush(); leave(code)
for p in sys.argv[1].split(","): __import__(p)
os._exit = _exit; sys.argv = sys.argv[2:]; runpy.run_path(sys.argv[0], run_name = "__main__")
