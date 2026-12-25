"""start_refused.py run.py ARGS: Studio, but Windows' loader refuses the library Triton compiles on this PC, with the words Smart App Control uses.
Only inside this server process; nothing on the PC changes. Studio's own handling is installed on top of it, as on a real PC."""
import os
import runpy
import sys
from importlib.machinery import ExtensionFileLoader

real = ExtensionFileLoader.create_module


def create_module(self, spec):
    if spec.name in ("cuda_utils", "hip_utils"):
        print("R21E_REFUSED", spec.origin, flush = True)
        raise ImportError(f"DLL load failed while importing {spec.name}: An Application Control policy has blocked this file.")
    return real(self, spec)


if __name__ == "__main__":
    ExtensionFileLoader.create_module = create_module
    sys.argv = sys.argv[1:]
    sys.path[0] = os.getcwd()
    runpy.run_path(sys.argv[0], run_name = "__main__")
