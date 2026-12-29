import sys
class _Block:
    BLOCK = ("torch", "torchao", "torchvision", "triton", "bitsandbytes", "xformers")
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in self.BLOCK:
            raise ModuleNotFoundError(f"No module named '{name}'", name=name)
        return None
sys.meta_path.insert(0, _Block())
