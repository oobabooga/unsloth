"""reload.py OUT WORK OLD NEW: old release, main and main with the repair; how long the same picture model takes to load again. Passes: old new fix fix new old."""
import json, os, statistics as st, subprocess, sys
from pathlib import Path
O, W, OLD, NEW = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), sys.argv[3], sys.argv[4]; H = Path(__file__).resolve().parent; O.mkdir(parents=True, exist_ok=True); W.mkdir(parents=True, exist_ok=True)
def one(tree, do, n): return subprocess.run([sys.executable, "-u", str(H / "reload_one.py"), str(O), str(W), tree, OLD if tree == "old" else NEW, do, str(n)]).returncode
rc = {t: one(t, "install", 0) for t in ("old", "new") if not (O / f"install_{t}_0.json").exists()}
if any(rc.values()): print("VERDICT TEST ERROR an installer failed", rc, "\nDONE exit 2", flush=True); sys.exit(2)
def fix(back=False):
    q = subprocess.run(["git", "-C", str(W / "new/src"), "-c", "core.autocrlf=false", "apply", *(["-R"] if back else []), str(H / "fix.diff")], capture_output=True, text=True); print("REPAIR", "out" if back else "in", q.returncode, q.stderr[-300:], flush=True)
    if q.returncode: print("VERDICT TEST ERROR the repair does not apply\nDONE exit 2", flush=True); sys.exit(2)
R, bad = {}, []
def run(arm, n):
    if arm == "fix": fix()
    tree = "old" if arm == "old" else "new"; k = f"{arm}{n}"; r = one(tree, "reload", k)
    if arm == "fix": fix(True)
    f = O / f"reload_{tree}_{k}.json"; d = json.loads(f.read_text()) if f.exists() else {}; R.setdefault(arm, []).append(d) if not n.endswith("s") else None
    if r or not d.get("rows"): bad.append([k, r, str(d.get("test error"))[:300]])
for arm, n in (("old", "1"), ("new", "1"), ("fix", "1"), ("fix", "2"), ("new", "2"), ("old", "2"), ("old", "3s"), ("new", "3s"), ("fix", "3s")): run(arm, n)
print("\nTABLE | arm | keep models | loads | plan s | answer s | until ready s | server ms: median | least | most | in all s: median | least | most | processes per load |")
M = {}
for mode in ("off", "fit"):
    for arm in ("old", "new", "fix"):
        v = [x for d in R[arm] for x in d.get("rows", []) if x["mode"] == mode]; n = len(v); v = [x for x in v if not x["asked"]]; print("COUNTED", arm, mode, len(v), "of", n, "loads; the others asked the Hub")
        if len(v) < 8: bad.append([arm, mode, f"{len(v)} loads that did not ask the Hub, 8 needed"]); continue
        a = sorted(x["all"] for x in v); M[arm, mode] = st.median(a); m = lambda k: round(st.median(x[k] for x in v), 3)
        print("TABLE |", " | ".join(map(str, (arm, mode, len(v), m("plan"), m("answer"), m("ready"), round(st.median(x["ms"] for x in v)), round(min(x["ms"] for x in v)), round(max(x["ms"] for x in v)), round(M[arm, mode], 3), a[0], a[-1], "; ".join(f"{' '.join(q[0])} {q[1]} s" for q in v[len(v) // 2]["ran"])))), "|")
px = {(d.get("steps") or {}).get(s, {}).get("pixels") for ds in R.values() for d in ds for s in ("picture", "last picture")}; print("PIXELS", "same" if len(px) == 1 and None not in px else px)
ok = not bad and all((a, m) in M for a in ("old", "new", "fix") for m in ("off", "fit")) and len(px) == 1
X = {(a, m): st.median(x["ms"] for d in R[a] for x in d.get("rows", []) if x["mode"] == m and not x["asked"]) for a, m in M}
if ok: print("ANSWER server ms fit: old", X["old", "fit"], "main", X["new", "fit"], "repair", X["fix", "fit"], "| off: old", X["old", "off"], "main", X["new", "off"], "repair", X["fix", "off"])
if ok: print("ANSWER main against old, fit:", round(M["new", "fit"] - M["old", "fit"], 3), "s; off:", round(M["new", "off"] - M["old", "off"], 3), "s | repair against old, fit:", round(M["fix", "fit"] - M["old", "fit"], 3), "s; off:", round(M["fix", "off"] - M["old", "off"], 3), "s")
print("VERDICT", "MEASURED" if ok else "TEST ERROR", bad, "\nDONE exit", 0 if ok else 2, flush=True)
