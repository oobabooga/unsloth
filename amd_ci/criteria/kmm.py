"""Trial of a Windows test script (diagnostic)."""
TITLE = "klein with and without --mmap on Windows, script trial"
MODE = "differential"
DIAGNOSTIC = True
NEEDS = ["gpu", "vulkan"]
def gates(obs): return [("the script ended with a verdict", "Z VERDICT" in str((obs.get("base") or {}).get("out", "")), str((obs.get("base") or {}).get("err", ""))[-500:])]
def base_shows_defect(b): return True, "diagnostic"
def head_is_fixed(h): return True, "diagnostic"
def table(obs): return "```\n" + str((obs.get("base") or {}).get("out", "")) + "\n```"
