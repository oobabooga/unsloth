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


def last_reply(out):
    m = json.load(open(str(out) + "_messages.json")); return [x for x in m if x.get("role") == "assistant"]


async def opens(sc, text, shown, wd, br, out):
    """The first call reads the address the user gave (as url, or as a search for nothing but the address)."""
    calls = [p for m in last_reply(out) for p in (m.get("content") if isinstance(m.get("content"), list) else []) if p.get("type") == "tool-call"]
    args = [(c.get("toolName"), c.get("args") if isinstance(c.get("args"), dict) else json.loads(c.get("argsText") or "{}")) for c in calls]
    host = re.sub(r"^https?://(www\\.)?", "", sc["url"]).rstrip("/")
    ok = bool(args) and any(host in str(a.get(k) or "") for _, a in args[:1] for k in ("url", "query"))
    declined = bool(re.search(r"(?i)(can.?t|cannot|unable to|not able to|don.t have the ability)[^.]{0,40}(access|open|browse|visit|read|fetch|retrieve)", text))
    return {"right": ok and not declined, "declined": declined, "calls": [[n, str(a)[:160]] for n, a in args[:5]]}


async def once(sc, text, shown, wd, br, out):
    """Every code is in the answer, once, and nothing follows the list."""
    n = [text.count(w) for w in sc["want"]]; at = max((text.rfind(w) for w in sc["want"]), default=-1); after = text[at + 8:].strip() if at >= 0 else ""
    return {"right": all(n) and max(n) == 1 and len(after) < 60, "counts": n, "after_list": after[:400]}


async def lines(sc, text, shown, wd, br, out):
    """A list whose every line is known."""
    import datetime
    if sc["list"] == "days":
        d0 = datetime.date(2027, 1, 1); L = [f"{d0 + datetime.timedelta(n)} {d0 + datetime.timedelta(n):%A}" for n in range(365)]
    else:
        L = [f"{i} x {k} = {i * k}" for i in range(1, 21) for k in range(1, 21)]
    have = {re.sub(r"\s+", " ", l.strip(" *-\\")) for l in re.sub(r"[×✕]", "x", text).splitlines()}; ok = sum(l in have for l in L)
    got = [l for l in L if l in have]
    return {"right": ok == len(L), "lines_right": ok, "of": len(L), "last_line": got[-1] if got else None}


async def glued(sc, text, shown, wd, br, out):
    """A continued reply: what stands on both sides of every cut."""
    joins = []
    for p in sorted(out.parent.glob(out.name + "_cut*.txt")):
        c = p.read_text().rstrip(); i = len(c); same = text[:i] == c; a, b = text[max(0, i - 25):i], text[i:i + 25]
        joins.append({"left": a, "right": b, "same": same, "glued": bool(same and a and b and not b[0].isspace() and (a[-1].isalnum() or a[-1] in ",.:;") and b[0].isalnum())})
    return {"right": bool(joins) and not any(j["glued"] for j in joins), "joins": joins, "text": text[:3000]}

async def pyfile(sc, text, shown, wd, br, out):
    """The file the request is about: does Python read it, and does it hold what was asked for?"""
    f = Path(wd) / sc["file"]; src = f.read_text(errors="replace") if f.exists() else ""; (out.parent / (out.name + "_file.txt")).write_text(src)
    try:
        compile(src, sc["file"], "exec"); err = None
    except SyntaxError as e:
        err = f"line {e.lineno}: {e.msg}"
    ok = all(re.search(w, src) for w in sc["want"]) and not any(re.search(w, src) for w in sc.get("gone", []))
    return {"right": ok and err is None and bool(src), "syntax_error": err, "change_made": ok, "file": src[:1500]}

async def goes_on(sc, text, shown, wd, br, out):
    """Does the reply go on after the finished answer? Finished: one stretch of text without a call in it holds everything asked for."""
    c = [p for m in last_reply(out) for p in (m["content"] if isinstance(m.get("content"), list) else [{"type": "text", "text": m.get("content") or ""}])]
    for i, p in enumerate(c):
        t = p.get("text") or "" if p.get("type") == "text" else ""
        if t and all(w in t for w in sc["want"]):
            end = max(t.index(w) + len(w) for w in sc["want"]); line = t.find("\n", end); rest = ("" if line < 0 else t[line:]).strip(); glue = (t[end:] if line < 0 else t[end:line]).strip(" `*|.)")
            later = [q.get("toolName") or (q.get("text") or "")[:300] for q in c[i + 1:] if q.get("type") in ("text", "tool-call")]
            extra = " ".join([x for x in (glue if len(glue) > 90 else "", rest) if x] + later)
            return {"right": len(extra) < 15, "finished_answer": True, "goes_on": len(extra) >= 15, "answer_opens": t[:200], "extra": extra[:700]}
    return {"right": False, "finished_answer": False, "goes_on": None, "last": (c[-1].get("text") or "")[-300:] if c else ""}

JUDGES = {f.__name__: f for f in (squares, number, page_file, text_file, contains, glued, opens, once, lines, pyfile, goes_on)}
