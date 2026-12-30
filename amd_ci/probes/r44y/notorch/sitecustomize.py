"""An install without PyTorch: the packages are not found, as if they were never installed."""
import importlib.metadata as md, sys
BLOCK = ("torch", "torchao", "torchvision", "torchaudio", "triton", "bitsandbytes", "xformers")


class _Without:
    def __init__(self, real): self.real = real
    def find_spec(self, name, path = None, target = None): return None if name.split(".")[0] in BLOCK else self.real.find_spec(name, path, target)
    def __getattr__(self, name): return getattr(self.real, name)


sys.meta_path[:] = [_Without(f) for f in sys.meta_path]
_real = md.Distribution.from_name.__func__


def _from_name(cls, name):
    if name.lower() in BLOCK: raise md.PackageNotFoundError(name)
    return _real(cls, name)


md.Distribution.from_name = classmethod(_from_name)
