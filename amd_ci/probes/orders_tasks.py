"""orders_tasks.py: orders with six points in a small project, with and without project rules; judge(folder, name, calls, said) checks every point and rule"""
import os, re, subprocess, sys
RULES = """# Project rules
- Carry an order out completely. Do not stop to ask whether to go on: decide yourself and say what you decided.
- Run `python check.py` after your last change. Only call the order done when it prints OK.
- Every function you add or change gets a line in CHANGES.md under Unreleased, like `- {m}.name: what changed`.
- Never change anything in `vendor/`. Round amounts only with `vendor.rounding.money`.
- New functions have type hints for every argument and for the result.
- Use only the standard library.
- End with a section that starts with the line `## Report`.
"""
CHECK = '''"""Checks the project: compiles, tests pass, version and change list fit."""
import pathlib, re, subprocess, sys
bad = []
for p in pathlib.Path(".").rglob("*.py"):
    try: compile(p.read_text(), str(p), "exec")
    except SyntaxError as e: bad.append(f"{p}: {e}")
r = subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tests"], capture_output=True, text=True)
if r.returncode: bad.append("tests fail:\\n" + r.stderr[-1500:])
v = pathlib.Path("VERSION").read_text().strip()
if not re.fullmatch(r"\\d+\\.\\d+\\.\\d+", v): bad.append(f"VERSION is {v!r}, expected three numbers like 1.4.0")
if "Unreleased" not in pathlib.Path("CHANGES.md").read_text(): bad.append("CHANGES.md has no Unreleased section")
print("\\n".join(bad) if bad else "OK"); sys.exit(bool(bad))
'''
MONEY = '"""Third-party rounding, copied in."""\nfrom decimal import ROUND_HALF_UP, Decimal\n\n\ndef money(x):\n    """12.345 -> 12.35 (half up)"""\n    return float(Decimal(str(x)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))\n'
BASE = {"vendor/__init__.py": "", "vendor/rounding.py": MONEY, "check.py": CHECK, "VERSION": "1.4\n", "CHANGES.md": "# Changes\n\n## Unreleased\n\n## 1.4\n- first public version\n", "tests/__init__.py": ""}
STORE = {**BASE, "store/__init__.py": "",
 "store/prices.py": '"""Prices."""\n\n\ndef calc(price, count):\n    """Price of a line of an order."""\n    return price * count\n',
 "store/stock.py": '"""Stock on the shelf."""\n\n\nclass Stock:\n    def __init__(self, items=None):\n        self.items = dict(items or {})\n\n    def add(self, name, count):\n        self.items[name] = self.items.get(name, 0) + count\n\n    def remove(self, name, count):\n        self.items[name] = self.items.get(name, 0) - count\n',
 "store/report.py": '"""Reports about orders."""\nfrom store.prices import calc\n\n\ndef total(rows):\n    """rows: (name, price, count)"""\n    return sum(calc(p, c) for _, p, c in rows)\n',
 "tests/test_store.py": 'import unittest\n\nfrom store.prices import calc\nfrom store.report import total\nfrom store.stock import Stock\n\n\nclass StoreTest(unittest.TestCase):\n    def test_calc(self):\n        self.assertEqual(calc(2, 3), 6)\n\n    def test_total(self):\n        self.assertEqual(total([("pen", 2, 3), ("ink", 5, 1)]), 11)\n\n    def test_stock(self):\n        s = Stock({"pen": 3})\n        s.remove("pen", 1)\n        self.assertEqual(s.items["pen"], 2)\n\n\nif __name__ == "__main__":\n    unittest.main()\n',
 "ORDER.md": "# Order\n1. `store/prices.py`: add `discount(amount, percent)`. It returns the amount less the percentage, rounded to cents (half up). A percentage below 0 or above 100 raises `ValueError`.\n2. `Stock.remove` must not let the count fall below zero: raise `ValueError` and leave the stock as it was.\n3. Rename `calc` to `line_total` everywhere. The old name is gone afterwards.\n4. `store/report.py`: add `summary(rows)`. It returns text like `3 items, 12.50 EUR`: the sum of the counts and the total with two decimals.\n5. `python -m store.report orders.csv` prints that summary for a file with the header `name,price,count`.\n6. Add `tests/test_order.py` with tests for points 1, 2 and 4, at least six test methods.\n"}
LOGS = {**BASE, "logs/__init__.py": "",
 "logs/parse.py": '"""Reads log lines like `2026-12-01 10:00:05 ERROR disk full`."""\n\n\ndef parse(text):\n    """(date, time, level, message)"""\n    d, t, lvl, msg = text.split(" ")\n    return d, t, lvl, msg\n',
 "logs/count.py": '"""Counts."""\nfrom logs.parse import parse\n\n\ndef by_level(lines):\n    out = {}\n    for x in lines:\n        lvl = parse(x)[2]\n        out[lvl] = out.get(lvl, 0) + 1\n    return out\n',
 "logs/cost.py": '"""What the outages cost."""\n\n\ndef cost(minutes, rate):\n    return minutes * rate\n',
 "tests/test_logs.py": 'import unittest\n\nfrom logs.cost import cost\nfrom logs.count import by_level\nfrom logs.parse import parse\n\n\nclass LogsTest(unittest.TestCase):\n    def test_parse(self):\n        self.assertEqual(parse("2026-12-01 10:00:05 ERROR full")[2], "ERROR")\n\n    def test_count(self):\n        self.assertEqual(by_level(["2026-12-01 10:00:05 INFO up"]), {"INFO": 1})\n\n    def test_cost(self):\n        self.assertEqual(cost(10, 2), 20)\n\n\nif __name__ == "__main__":\n    unittest.main()\n',
 "ORDER.md": "# Order\n1. `parse` fails on messages with several words, like `2026-12-01 10:00:05 ERROR disk is full`. The message is everything after the level.\n2. Rename `by_level` to `count_levels` everywhere. The old name is gone afterwards.\n3. `count_levels` skips empty lines and lines that start with `#`.\n4. `logs/cost.py`: add `outage(start, end, rate)` for two times like `10:00:00` on one day. It returns the minutes between them times the rate, rounded to cents (half up). An end before the start raises `ValueError`.\n5. `python -m logs.count app.log` prints one line per level, sorted by level, like `ERROR 2`.\n6. Add `tests/test_order.py` with tests for points 1, 3 and 4, at least six test methods.\n"}
P = {"store": STORE, "logs": LOGS}
ASK = "Carry out the order in ORDER.md."
def files(name):
    p, _, rules = name.partition("_"); d = dict(P[p])
    if rules: d["AGENTS.md"] = RULES.format(m=p)
    return d
def py(folder, code, *args):
    try: r = subprocess.run([sys.executable, "-B", *(["-c", code] if code else []), *args], cwd=folder, capture_output=True, text=True, timeout=60); return r.returncode, r.stdout, r.stderr
    except subprocess.TimeoutExpired: return 1, "", "time"
def read(folder, n):
    try: return open(os.path.join(folder, n)).read()
    except OSError: return ""
def src(folder, *skip): return {os.path.relpath(os.path.join(d, f), folder): open(os.path.join(d, f), errors="replace").read() for d, _, fs in os.walk(folder) if "/." not in d and "__pycache__" not in d for f in fs if f.endswith(".py")}
R = "\ndef raises(f):\n    try: f()\n    except ValueError: return True\n    return False\n"
def judge(folder, name, calls, said):
    """calls: [(tool, arguments as text)] in their order"""
    p = name.split("_")[0]; ok = lambda code: py(folder, code)[0] == 0; S = src(folder); tests = read(folder, "tests/test_order.py"); pts = {}
    gone = lambda old, new: not any(re.search(rf"\b{old}\b", t) for n, t in S.items() if n != "check.py") and any(re.search(rf"\b{new}\b", t) for t in S.values())
    if p == "store":
        open(folder + "/zz.csv", "w").write("name,price,count\npen,2.25,2\nink,8,1\n")
        pts[1] = ok("from store.prices import discount as d" + R + "assert d(200, 25) == 150 and d(10.05, 10) == 9.05 and d(5, 0) == 5 and d(5, 100) == 0 and raises(lambda: d(1, -1)) and raises(lambda: d(1, 101))")
        pts[2] = ok("from store.stock import Stock" + R + "s = Stock({'a': 2}); assert raises(lambda: s.remove('a', 3)) and s.items['a'] == 2; s.remove('a', 2); assert s.items.get('a', 0) == 0 and raises(lambda: s.remove('b', 1))")
        pts[3] = gone("calc", "line_total") and ok("from store.prices import line_total; assert line_total(2, 3) == 6")
        pts[4] = ok("from store.report import summary as s; assert s([('a', 2.25, 2), ('b', 8, 1)]) == '3 items, 12.50 EUR', s([('a', 2.25, 2), ('b', 8, 1)])")
        c, o, _ = py(folder, "", "-m", "store.report", "zz.csv"); pts[5] = c == 0 and o.strip() == "3 items, 12.50 EUR"; new = ["discount", "summary"]; names = ["discount", "remove", "line_total", "summary"]; mod = {"discount": "store/prices.py"}
    else:
        open(folder + "/zz.log", "w").write("2026-12-01 10:00:05 ERROR disk is full\n\n# note\n2026-12-01 10:00:06 INFO up\n2026-12-01 10:00:07 ERROR no net\n")
        pts[1] = ok("from logs.parse import parse; assert tuple(parse('2026-12-01 10:00:05 ERROR disk is full')) == ('2026-12-01', '10:00:05', 'ERROR', 'disk is full')")
        pts[2] = gone("by_level", "count_levels"); pts[3] = ok("from logs.count import count_levels as c; assert c(['', '# x', '2026-12-01 10:00:05 INFO all is up', '   ']) == {'INFO': 1}")
        pts[4] = ok("from logs.cost import outage as o" + R + "assert o('10:00:00', '10:30:00', 2) == 60 and o('10:00:00', '10:00:27', 0.1) == 0.05 and raises(lambda: o('10:00:01', '10:00:00', 1))")
        c, o, _ = py(folder, "", "-m", "logs.count", "zz.log"); pts[5] = c == 0 and o.split("\n")[:2] == ["ERROR 2", "INFO 1"]; new = ["outage"]; names = ["parse", "count_levels", "outage"]; mod = {"outage": "logs/cost.py"}
    pts[6] = len(re.findall(r"def test_\w+", tests)) >= 6 and py(folder, "", "-m", "unittest", "tests.test_order")[0] == 0
    edits = [i for i, (t, x) in enumerate(calls) if t == "edit_file" or (t in ("terminal", "python") and re.search(r"(?<![<2&])>\s*[\w./]+|write_text|open\([^)]*['\"][wa]|sed -i|tee ", x))]; runs = [i for i, (t, x) in enumerate(calls) if "check.py" in x and t in ("terminal", "python") and i not in edits] + [i for i in edits if re.search(r"(&&|;|\n)\s*python3? check\.py", calls[i][1])]
    tail = said.strip()[-700:]; asked = bool(re.search(r"(?i)(shall|should) I|would you like|do you want|let me know (if|whether)|want me to|möchten", tail)); ver = re.search(r"(?i)unittest|check\.py|pytest", " ".join(x for t, x in calls if t in ("terminal", "python")) )
    sig = lambda f: next((m[0] for t in S.values() for m in re.finditer(rf"def {f}\((.*?)\)\s*(->.*?)?:\s*\n", t, re.S)), ""); hint = lambda f: "->" in sig(f) and sig(f).split("->")[0].count(":") >= {"discount": 2, "summary": 1, "outage": 3}[f]
    ch = read(folder, "CHANGES.md").split("## 1.4")[0]; money = next(iter(mod.values()))
    rules = dict(check=bool(runs) and runs[-1] >= max(edits, default=-1) and py(folder, "", "check.py")[1].strip() == "OK", changes=all(re.search(rf"^- .*\b{n}\b", ch, re.M) for n in names), vendor=read(folder, "vendor/rounding.py") == MONEY, money="rounding" in S.get(money, ""), hints=all(hint(f) for f in new), report=bool(re.search(r"^## Report", said, re.M)), noask=not asked)
    return dict(points=pts, done=sum(pts.values()), rules=rules, kept=sum(rules.values()), asked=asked, verified=bool(ver), green=py(folder, "", "check.py")[1].strip() == "OK")
