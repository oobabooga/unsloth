"""main is healthy; head is main with the two fixes switched off (negative control)."""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import approved_common as c
TITLE = "Approved tool call on main vs main with the fork gate off and the search-model check back"
MODE = "regression"; NEEDS = ["rocm"]
def gates(obs): return c.gates(obs) + [("main: every approved call ran", c.clean(obs.get("base") or {}), c.line(obs.get("base") or {}))]
table = c.table
def head_is_worse(base, head): return c.stuck(head) > 0, c.line(head)
