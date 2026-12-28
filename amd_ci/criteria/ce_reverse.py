from pathlib import Path
import importlib.util

spec=importlib.util.spec_from_file_location("ce_forward",Path(__file__).with_name("ce_devices.py"))
normal=importlib.util.module_from_spec(spec)
spec.loader.exec_module(normal)
TITLE="Order-reversed comparison: PR first, merge base second"
MODE="regression"
NEEDS=normal.NEEDS

def reverse(obs):
    return dict(obs,base=obs["head"],head=obs["base"])

def gates(obs):
    return normal.gates(reverse(obs))

def head_is_worse(first,second):
    return (not (normal.head_is_fixed(first) and normal.base_shows_defect(second)),
        "PR first, unpatched second: check PR correctness and base reproduction")

def table(obs):
    return "Reordered by revision, not execution order: "+normal.table(reverse(obs))
