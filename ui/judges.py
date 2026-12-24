"""Did the reply do what was asked? Each judge returns {"right": bool, ...}."""
import json, re, subprocess, sys
from pathlib import Path


async def squares(sc, text, shown, wd, br, out):
    n = sc.get("n", 400); t = text.replace(",", ""); have = {}
    for m in re.finditer(r"(?m)^\W*(\d+)\W+(?:\d+\W+){0,1}?(\d+)\W*$", t):
        have.setdefault(int(m[1]), int(m[2]))
    ok = sum(have.get(i) == i * i for i in range(1, n + 1)); last = max(have, default=0)
    return {"right": ok == n, "lines_right": ok, "last_line": last}


async def number(sc, text, shown, wd, br, out):
    a = str(sc["answer"]); t = text.split("</think>")[-1].replace(",", "")
    box = re.findall(r"boxed\{([^{}]*)\}", t); tail = t[-400:]
    got = box[-1] if box else None
    return {"right": (got.strip() == a) if got else bool(re.search(rf"(?<!\d){re.escape(a)}(?!\d)", tail)), "boxed": got}


async def page_file(sc, text, shown, wd, br, out):
    """An HTML file the model wrote: is it whole, does it run without a script error, does it have what was asked?"""
    fs = sorted(Path(wd).rglob("*.html"), key=lambda p: -p.stat().st_size) if Path(wd).exists() else []
    if not fs:
        return {"right": False, "file": None}
    src = fs[0].read_text(errors="replace"); errs = []
    (out.parent / (out.name + "_file.html")).write_text(src)
    page = await br.new_page(viewport={"width": 900, "height": 900})
    page.on("pageerror", lambda e: errs.append(str(e)[:200])); page.on("dialog", lambda d: d.dismiss())
    await page.goto("file://" + str(fs[0])); await page.wait_for_timeout(1500)
    await page.screenshot(path=str(out) + "_page.png"); body = await page.inner_text("body"); await page.close()
    n = len(re.findall(sc["count"], src)); whole = "</html>" in src
    return {"right": whole and not errs and n >= sc["need"], "file": fs[0].name, "size": len(src), "whole": whole, "script_errors": errs, "count": n, "shown": body[:300]}


async def text_file(sc, text, shown, wd, br, out):
    fs = [p for p in Path(wd).rglob(sc["file"])] if Path(wd).exists() else []
    if not fs:
        return {"right": False, "file": None, "all": [p.name for p in Path(wd).rglob("*")][:20] if Path(wd).exists() else []}
    src = fs[0].read_text(errors="replace"); (out.parent / (out.name + "_file.txt")).write_text(src)
    found = [w for w in sc["parts"] if re.search(w, src)]
    return {"right": len(found) == len(sc["parts"]) and len(src.split()) >= sc.get("words", 0), "parts": len(found), "words": len(src.split())}


async def contains(sc, text, shown, wd, br, out):
    t = text.lower().replace(",", ""); have = [w for w in sc["want"] if re.search(w.lower(), t)]; bad = [w for w in sc.get("not", []) if re.search(w.lower(), t)]
    return {"right": len(have) == len(sc["want"]) and not bad, "have": have, "bad": bad}


async def glued(sc, text, shown, wd, br, out):
    """A continued reply: every place where it was cut must keep its space or line break."""
    cuts = [p.read_text().rstrip() for p in sorted(out.parent.glob(out.name + "_cut*.txt"))]
    return {"right": None, "cuts": [c[-60:] for c in cuts], "text": text}

JUDGES = {f.__name__: f for f in (squares, number, page_file, text_file, contains, glued)}
