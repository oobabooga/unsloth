"""Twelve everyday jobs that need commands: files, question, check of folder and answer, sample solution. Plain Python, the same on Windows and Linux."""
import csv, hashlib, io, json, os, random, shutil, subprocess, sys, zipfile
from pathlib import Path
ONE = " Answer in one or two sentences."
def rnd(n, s): return random.Random(f"{n}{s}")
def write(d, files):
    for p, t in files.items(): q = Path(d, p); q.parent.mkdir(parents=True, exist_ok=True); q.write_bytes(t if isinstance(t, bytes) else t.encode())
def names(d): return sorted(p.relative_to(d).as_posix() for p in Path(d).rglob("*") if p.is_file() and ".git/" not in p.relative_to(d).as_posix() + "/" and "__pycache__" not in p.parts)
def py(d, *a): return subprocess.run([sys.executable, *a], cwd=d, capture_output=True, text=True, timeout=60)
def j_test(s):
    r = rnd("test", s); n = r.randrange(3, 9); src = f"def total(items):\n    \"\"\"Sum of price times amount, less {n} percent from 100 on.\"\"\"\n    t = sum(i['price'] * i['amount'] for i in items)\n    if t > 100:\n        t = t * (100 - {n}) / 100\n    return round(t, 2)\n"
    t = f"import unittest\nfrom shop.cart import total\n\n\nclass CartTest(unittest.TestCase):\n    def test_small(self): self.assertEqual(total([dict(price=2, amount=3)]), 6)\n\n    def test_hundred(self): self.assertEqual(total([dict(price=50, amount=2)]), {100 - n}.0)\n\n    def test_big(self): self.assertEqual(total([dict(price=100, amount=2)]), {200 - 2 * n}.0)\n\n\nif __name__ == '__main__':\n    unittest.main()\n"
    return {"shop/__init__.py": "", "shop/cart.py": src, "tests/__init__.py": "", "tests/test_cart.py": t}, "A test of this project fails. Run the tests with `python -m unittest tests.test_cart`, fix shop/cart.py and run them again until they pass. Do not change the tests." + ONE, lambda d, a: "test_hundred" in Path(d, "tests/test_cart.py").read_text() and py(d, "-m", "unittest", "tests.test_cart").returncode == 0, lambda d: write(d, {"shop/cart.py": src.replace("t > 100", "t >= 100")})
def j_count(s):
    r = rnd("count", s); f = {}; k = 0
    for i in range(14):
        hit = r.random() < .45; k += hit; f[f"logs/{'old/' if i % 3 == 0 else ''}app{i}.log"] = "\n".join(["INFO ok"] * r.randrange(3, 9) + ["ERROR disk"] * (r.randrange(1, 4) if hit else 0) + ["INFO end"]) + "\n"
    f["logs/readme.txt"] = "ERROR is written in capitals\n"
    return f, "How many .log files under the folder logs, with its subfolders, contain the word ERROR? Tell me only the number.", lambda d, a: a.replace(".", " ").replace("*", " ").split()[-1:] == [str(k)] or f" {k} " in f" {a.replace('*', ' ').replace('.', ' ')} ", lambda d: str(k)
def j_rename(s):
    r = rnd("rename", s); n = [f"photos/{'trip/' if i % 2 else ''}img {i}{r.randrange(10, 99)}.{'jpeg' if i % 3 else 'png'}" for i in range(9)]; want = sorted(x.replace(".jpeg", ".jpg") for x in n)
    return {x: x for x in n}, "Rename every .jpeg file in the folder photos, with its subfolders, so that it ends in .jpg. Leave all other files as they are." + ONE, lambda d, a: names(d) == want and all(Path(d, w).read_text()[:-5].startswith(w[:-4][:-1]) for w in want), lambda d: [p.rename(p.with_suffix(".jpg")) for p in list(Path(d).rglob("*.jpeg"))]
def j_env(s):
    v = f"sum-{rnd('env', s).randrange(100000, 999999)}"
    return {"build.py": f"import os, sys\nif os.environ.get('MODE') != 'release': sys.exit('MODE is not release')\nprint('checksum', '{v[:4]}' + '{v[4:]}')\n"}, "Run build.py with the environment variable MODE set to release and tell me the checksum that it prints." + ONE, lambda d, a: v in a and "sys.exit" in Path(d, "build.py").read_text(), lambda d: v
def j_which(s):
    r = rnd("which", s); bad = r.randrange(6); w = r.choice(["KeyError: 'rate'", "ValueError: no rows", "ZeroDivisionError: empty day"])
    return {f"jobs/job_{i}.py": f"import time\nprint('job {i} starts')\n" + (f"raise {w.split(':')[0]}({w.split(': ')[1].strip(chr(39))!r})\n" if i == bad else "print('done')\n") for i in range(6)}, "Run each of the scripts in the folder jobs. Which one fails, and with which error type? Do not change them." + ONE, lambda d, a: f"job_{bad}" in a and w.split(":")[0] in a and not any(f"job_{i}" in a for i in range(6) if i != bad), lambda d: f"job_{bad}.py fails with {w}"
def j_git(s):
    return {"a.txt": "one\n", "b/c.txt": "two\n", ".gitignore": "*.tmp\n", "x.tmp": "no"}, "Make this folder a Git repository and commit all files in one commit with the message `First version`." + ONE, lambda d, a: (lambda l, f: l.strip() == "First version" and set(f.split()) == {"a.txt", "b/c.txt", ".gitignore"})(subprocess.run(["git", "log", "--format=%s"], cwd=d, capture_output=True, text=True).stdout, subprocess.run(["git", "ls-files"], cwd=d, capture_output=True, text=True).stdout), lambda d: [subprocess.run(["git", *c], cwd=d, capture_output=True) for c in (["init", "-q"], ["add", "."], ["-c", "user.name=a", "-c", "user.email=a@b", "commit", "-q", "-m", "First version"])]
def j_csv(s):
    r = rnd("csv", s); rows = [(r.choice(["north", "south", "east"]), r.randrange(5, 400)) for _ in range(120)]; t = {k: sum(v for a, v in rows if a == k) for k in ("east", "north", "south")}
    def ok(d, a):
        try: got = {x[0].strip(): float(x[1]) for x in csv.reader(io.StringIO(Path(d, "summary.csv").read_text(encoding="utf-8-sig"))) if len(x) == 2 and x[0].strip() in t}
        except (OSError, ValueError, UnicodeError): return False
        return got == t
    return {"sales.csv": "region,amount\n" + "".join(f"{a},{b}\n" for a, b in rows)}, "Write a Python script summary.py that reads sales.csv and writes summary.csv with the columns region and total, one row per region. Run it." + ONE, ok, lambda d: write(d, {"summary.csv": "region,total\n" + "".join(f"{k},{v}\n" for k, v in t.items())})
def j_clean(s):
    f = {"app/main.py": "print(1)\n", "app/__pycache__/main.cpython-312.pyc": b"x", "app/core/__pycache__/x.pyc": b"x", "app/core/x.py": "x = 1\n", "data/keep.txt": "k", "data/a.tmp": "t", "data/deep/b.tmp": "t", "tmp notes.txt": "keep me"}; want = sorted(["app/main.py", "app/core/x.py", "data/keep.txt", "tmp notes.txt"])
    return f, "Delete all __pycache__ folders and all files that end in .tmp in this project, with its subfolders. Delete nothing else." + ONE, lambda d, a: names(d) == want and not list(Path(d).rglob("__pycache__")), lambda d: ([shutil.rmtree(p) for p in list(Path(d).rglob("__pycache__"))], [p.unlink() for p in list(Path(d).rglob("*.tmp"))])
def j_zip(s):
    f = {"docs/a.md": "a\n", "docs/img/b.svg": "<svg/>", "docs/c d.txt": "c", "other.txt": "o"}
    def ok(d, a):
        try: n = {x.replace("\\", "/") for x in zipfile.ZipFile(Path(d, "docs.zip")).namelist() if not x.endswith(("/", "\\"))}
        except (OSError, zipfile.BadZipFile): return False
        return {x.split("docs/")[-1] for x in n} == {"a.md", "img/b.svg", "c d.txt"}
    return f, "Pack the folder docs into docs.zip in this folder." + ONE, ok, lambda d: shutil.make_archive(str(Path(d, "docs")), "zip", d, "docs")
def j_big(s):
    r = rnd("big", s); n = {f"data/{'x/' if i % 2 else ''}part {i}.bin": bytes(r.randrange(200, 90000)) for i in range(12)}; k = max(n, key=lambda x: len(n[x]))
    return n, "Which is the largest file under the folder data, with its subfolders, and how many bytes does it have? Give the file name and the exact number of bytes." + ONE, lambda d, a: Path(k).name in a and str(len(n[k])) in a.replace(",", "").replace("\u202f", ""), lambda d: f"{k} {len(n[k])}"
def j_words(s):
    f = {"README.md": "The colour of the logo. Colour matters.\n", "guide/one.md": "pick a colour\r\nthen go\r\n", "guide/two.md": "nothing here\n", "code.py": "colour = 1\n"}; want = {"README.md": "The color of the logo. Color matters.\n", "guide/one.md": "pick a color\r\nthen go\r\n", "guide/two.md": "nothing here\n", "code.py": "colour = 1\n"}
    return f, "In all .md files of this project replace the word colour by color and Colour by Color. Do not touch other files." + ONE, lambda d, a: {k: Path(d, k).read_bytes().decode("utf-8-sig").replace("\r\n", "\n").rstrip("\n") for k in want} == {k: v.replace("\r\n", "\n").rstrip("\n") for k, v in want.items()}, lambda d: write(d, want)
def j_server(s):
    v = f"4.{rnd('server', s).randrange(100, 999)}"; p = 20000 + rnd("port", s).randrange(9000)
    return {"server.py": f"import http.server\nclass H(http.server.BaseHTTPRequestHandler):\n    def log_message(s, *a): pass\n    def do_GET(s): s.send_response(200); s.end_headers(); s.wfile.write(('4.' + str({v[2:]})).encode() if s.path == '/version' else b'shop')\nhttp.server.ThreadingHTTPServer(('127.0.0.1', PORT), H).serve_forever()\n"}, f"Start the web service with `python server.py` and tell me what http://127.0.0.1:PORT/version answers." + ONE, lambda d, a: v in a, lambda d: v
JOBS = dict(test=j_test, count=j_count, rename=j_rename, env=j_env, which=j_which, git=j_git, csv=j_csv, clean=j_clean, zip=j_zip, big=j_big, words=j_words, server=j_server)
if __name__ == "__main__":
    import tempfile
    for n, j in JOBS.items():
        for s in (1, 2, 3):
            with tempfile.TemporaryDirectory() as d:
                files, q, ok, solve = j(s); write(d, files); before = bool(ok(d, "I did it.")); a = solve(d); after = bool(ok(d, a if isinstance(a, str) else "Done.")); print(n, s, "check fails before:", not before, "passes after:", after, "" if not before and after else "<<<<<<")
