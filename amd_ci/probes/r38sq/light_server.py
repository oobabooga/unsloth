"""Studio's own server (run.py) in an install without PyTorch."""
import importlib.util, os, runpy, sys
print("LIGHT torch found:", importlib.util.find_spec("torch") is not None, flush = True)
sys.argv = sys.argv[1:]; sys.path.insert(0, os.getcwd()); runpy.run_path(sys.argv[0], run_name = "__main__")
