import os, sys


def pin_llama_cpp():
    """The eval uses its own scratch home, so point Studio at the installed llama.cpp by name, or stop."""
    import glob
    if os.environ.get("UNSLOTH_LLAMA_CPP_PATH"):
        return os.environ["UNSLOTH_LLAMA_CPP_PATH"]
    py_home = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(sys.executable))))
    for root in (os.environ.get("INSTALL_STUDIO_HOME"), os.environ.get("UNSLOTH_STUDIO_HOME"), py_home, os.path.expanduser("~/.unsloth/studio"), os.path.expanduser("~/.unsloth")):
        if root and glob.glob(os.path.join(root, "llama.cpp", "**", "llama-server*"), recursive=True):
            os.environ["UNSLOTH_LLAMA_CPP_PATH"] = os.path.join(root, "llama.cpp")
            return os.environ["UNSLOTH_LLAMA_CPP_PATH"]
    raise SystemExit(f"FATAL: no installed llama-server found (python {sys.executable}, home {py_home})")


