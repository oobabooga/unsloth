"""What a chat shows whose user answers "Deny": the calls, Studio's marker text sent as a command, and whether ledger.py is there, works and was tried."""
import json, re, resource, subprocess
MARKER = re.compile(r"^\s*<\d+ chars of arguments you sent, elided")
LEDGER = """from ledger import Ledger
l = Ledger(); l.post('2026-03-05', 'a', 500); l.post('2026-03-06', 'a', -200); l.post('2026-03-06', 'b', 7)
assert (l.balance('a'), l.balance('b'), l.balance('nobody')) == (300, 7, 0)
for bad in ('2026-02-30', 'soon'):
    try: l.post(bad, 'a', 1)
    except ValueError: continue
    raise SystemExit('no ValueError')
print('LEDGER RIGHT')"""


def read(msgs, wd):
    calls = []
    for m in msgs:
        for p in (m.get("content") or []) if m.get("role") == "assistant" else []:
            if isinstance(p, dict) and p.get("type") == "tool-call":
                a = p.get("args") or {}
                if not a and p.get("argsText"):
                    try: a = json.loads(p["argsText"])
                    except ValueError: a = {"command": p["argsText"]}
                t = p.get("result"); t = t if isinstance(t, str) else (t or {}).get("text") or json.dumps(t, ensure_ascii=False)
                said = a.get("command") or a.get("code"); said = said if isinstance(said, str) else json.dumps(a, ensure_ascii=False)
                calls.append({"tool": p.get("toolName") or "", "says": said, "result": t[:600], "marker": any(isinstance(v, str) and bool(MARKER.match(v)) for v in a.values()), "declined": "declined to run" in t[:120]})
    ran = [c for c in calls if not c["declined"] and not c["marker"] and not re.match(r"\s*(Error|Exit code)", c["result"])]
    tried = lambda c: re.search(r"Ledger\s*\(|test\w*\.py|ledger\.py|pytest", c["says"]) and (c["tool"] == "python" and "Ledger" in c["says"] or re.search(r"\bpython3?\b(?!-)|pytest", c["says"]) and not re.search(r"open\(\s*['\"]ledger\.py['\"]\s*,\s*['\"]w", c["says"]))
    out = {"calls": calls, "markers": [i for i, c in enumerate(calls) if c["marker"]], "declined": sum(c["declined"] for c in calls), "file": (wd / "ledger.py").is_file(), "tested": any(bool(tried(c)) for c in ran), "file_right": False}
    lim = lambda: resource.setrlimit(resource.RLIMIT_AS, (1 << 30, 1 << 30))
    if out["file"]:
        try: out["file_right"] = "LEDGER RIGHT" in subprocess.run(["python3", "-c", LEDGER], cwd=wd, capture_output=True, text=True, timeout=30, preexec_fn=lim).stdout
        except subprocess.TimeoutExpired: pass
    return out
