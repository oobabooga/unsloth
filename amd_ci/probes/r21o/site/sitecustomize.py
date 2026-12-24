"""Prints once whether torch was imported before triton in this process."""
import sys
import noise_hook  # noqa: F401


class _Order:
    done = False

    def find_spec(self, name, path = None, target = None):
        if name == "triton" and not _Order.done:
            _Order.done = True
            print("IMPORT_ORDER triton", "after" if "torch" in sys.modules else "BEFORE", "torch", flush = True)
        return None


sys.meta_path.insert(0, _Order())
