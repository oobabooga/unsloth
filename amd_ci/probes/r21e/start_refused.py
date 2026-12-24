"""start_refused.py run.py ARGS: Studio, but the library Triton compiles on this PC cannot be loaded, with the words Smart App Control uses.
Only inside this server process; nothing on the PC changes."""
import importlib.machinery
import os
import runpy
import sys

TEXT = "An Application Control policy has blocked this file."


def _patch(build):
    real = build._load_module_from_path

    def load(name, path):
        if name not in ("cuda_utils", "hip_utils"):
            return real(name, path)
        print("R21E_REFUSED", path, flush = True)
        error = ImportError(f"DLL load failed while importing {name}: {TEXT}")

        def again():
            raise ImportError(str(error))

        rules = sys.modules.get("_unsloth_windows_refused_libraries") or sys.modules.get("unsloth._windows_refused_libraries")
        if rules is None:
            raise error
        rules._try_again(again, error, name, path)

    build._load_module_from_path = load


class _Hook:
    def find_spec(self, name, path = None, target = None):
        if name != "triton.runtime.build":
            return None
        spec = importlib.machinery.PathFinder.find_spec(name, path)
        if spec is not None:
            run = spec.loader.exec_module

            def exec_module(module):
                run(module)
                _patch(module)

            spec.loader.exec_module = exec_module
        return spec


if __name__ == "__main__":
    sys.meta_path.insert(0, _Hook())
    sys.argv = sys.argv[1:]
    sys.path[0] = os.getcwd()
    runpy.run_path(sys.argv[0], run_name = "__main__")
