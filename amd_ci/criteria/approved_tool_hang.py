"""942 -> 942 with the two merged fixes: does an approved call run while text is embedded?"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import approved_common as c
TITLE = "Approved tool call while the ROCm CPU embedder works: v0.1.942 vs v0.1.942 + #25618 + #26300"
MODE = "differential"; NEEDS = ["rocm"]
gates = c.gates; table = c.table
def base_shows_defect(o): return c.stuck(o) > 0
def head_is_fixed(o): return c.clean(o)
