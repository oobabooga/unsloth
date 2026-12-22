"""What each side panel view costs while a long tool-heavy chat streams, types and scrolls.
panel_views.py NAME=DIST [NAME=DIST ...]   env: PB_REPO, PB_TURNS, PB_REPS, PB_VIEWS"""
import json, os, statistics, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _area_matrix as am
from playwright.sync_api import sync_playwright

TURNS = int(os.environ.get("PB_TURNS", "200")); REPS = int(os.environ.get("PB_REPS", "3"))
VIEWS = os.environ.get("PB_VIEWS", "closed,Activity,Files,Changes,Side chat").split(",")
AREAS = os.environ.get("PB_AREAS", "type,thread_scroll,stream").split(",")
am.MODE = None

def call(cid, tool, args, result):
    return {"type": "tool-call", "toolCallId": cid, "toolName": tool, "argsText": json.dumps(args), "args": args, "state": "result", "result": result}

def edit(n):
    body = "\n".join(f"    value_{n}_{k} = compute({k}, limit={n + k})" for k in range(12))
    return {"path": f"src/module_{n % 40}.py", "edits": [{"old_string": body, "new_string": body.replace("compute(3", "resolve(3").replace("compute(7", "resolve(7") + f"\n    extra_{n} = {n}"}]}

def todos(n, of=8):
    return {"todos": [{"id": str(k), "step": f"Step {k} of the job", "status": "completed" if k < n % of else "in_progress" if k == n % of else "pending"} for k in range(of)]}

plain_turn = am.turn
def turn(tid, t, parent):
    user, reply = plain_turn(tid, t, parent)
    extra = [call(f"ed_{t}_{k}", "edit_file", edit(t * 3 + k), "Edited the file.") for k in range(3)]
    if t % 5 == 0: extra.append(call(f"td_{t}", "update_todos", todos(t), "ok"))
    reply["content"] = [*reply["content"][:-1], *extra, reply["content"][-1]]
    return [user, reply]
am.turn = turn

plain_frames = am.stream_frames
def frames():
    out = plain_frames(); at = next(i for i, f in enumerate(out) if f.get("type") == "tool_start")
    extra = []
    think = out[1]
    for k in range(int(os.environ.get("PB_CALLS", "12"))):
        n = 5000 + k
        args = todos(k) if k % 4 == 0 else edit(n)
        tool = "update_todos" if k % 4 == 0 else "edit_file"
        extra += [think] * 4
        extra.append({"type": "tool_start", "tool_name": tool, "tool_call_id": f"live_{k}", "arguments": args})
        extra.append({"type": "tool_end", "tool_name": tool, "tool_call_id": f"live_{k}", "result": "Edited the file."})
    return out[:at] + extra + out[at:]
am.stream_frames = frames

TILE = """(label) => { const pane = document.querySelector('[aria-label="Browser tabs"]')?.closest('[data-browser-panel], aside, section') ?? document.body;
  const all = [...pane.querySelectorAll('button')].filter((b) => b.getClientRects().length && (b.textContent || '').trim().startsWith(label)); const b = all.at(-1); if (!b) return null; b.click(); return b.textContent.trim().slice(0, 60); }"""

def one(browser, base, view, shot=None):
    page = am.Page(browser, base, TURNS, {"name": "default", "set": dict(am.DEFAULT)}, am.settings_tabs())
    try:
        if view != "closed":
            if not page.act(("click", 'button[aria-label="Open side panel"], button[aria-label="New tab"]')): raise RuntimeError("no New tab button")
            page.page.wait_for_timeout(800)
            got = page.page.evaluate(TILE, view)
            if not got:
                if shot: page.page.screenshot(path=shot)
                raise RuntimeError(f"no tile {view}")
            page.page.wait_for_timeout(1500)
        cells = page.sweep(AREAS)
        if shot: page.page.screenshot(path=shot)
        nodes = page.page.evaluate("document.querySelectorAll('*').length")
        return cells, nodes, page.errors
    finally: page.close()

def main():
    dists = dict(a.split("=", 1) for a in sys.argv[1:]); out = Path(os.environ.get("PB_OUT", "out")); out.mkdir(parents=True, exist_ok=True)
    got = {}
    with sync_playwright() as p:
        browser = p.chromium.launch(channel=os.environ.get("PB_CHANNEL") or None, args=["--enable-precise-memory-info"])
        served = {n: am.serve_app(Path(d))[1] for n, d in dists.items()}
        for rep in range(REPS):
            names = list(dists) if rep % 2 == 0 else list(dists)[::-1]
            for view in VIEWS:
                for n in names:
                    try: cells, nodes, errs = one(browser, served[n], view, str(out / f"{n}_{view.replace(' ', '_')}.png") if rep == 0 else None)
                    except Exception as e: print("ERR", n, view, str(e)[:200], flush=True); continue
                    for area, c in cells.items(): got.setdefault((area, view, n), []).append({**c, "nodes": nodes})
                    print(rep, n, view, {a: (c.get("status"), round(c.get("main_ms", -1)), c.get("elements")) for a, c in cells.items()}, nodes, errs[:2], flush=True)
        browser.close()
    rows = [{"area": a, "view": v, "build": n, "main_ms": [round(r.get("main_ms", -1)) for r in rs], "cpu_ms": [round(r.get("cpu_ms", -1)) for r in rs], "longest": [round(r.get("longest_task_ms", -1)) for r in rs], "elements": [r.get("elements") for r in rs], "nodes": rs[0]["nodes"]} for (a, v, n), rs in got.items()]
    (out / "panel.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    med = statistics.median
    print("| area | view | build | main ms | cpu ms | longest task | elements restyled | DOM |\n|---|---|---|---|---|---|---|---|")
    for r in sorted(rows, key=lambda r: (r["area"], VIEWS.index(r["view"]), r["build"])):
        print(f"| {r['area']} | {r['view']} | {r['build']} | {med(r['main_ms'])} {r['main_ms']} | {med(r['cpu_ms'])} | {med(r['longest'])} | {med([e or 0 for e in r['elements']])} | {r['nodes']} |")
main()
