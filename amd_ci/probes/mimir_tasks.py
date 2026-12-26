"""Own tasks for a coding agent in a folder: name -> (prompt, files {path: text}, score(answer, folder) -> (right, all, [missing]))."""
import hashlib, os, random, re, subprocess, sys, urllib.request

WORDS = "alpha beta gamma delta river stone cloud metal paper glass field window garden market bridge signal".split()
GOODS = "apples|bread|candles|dates|envelopes|flour|glue|honey|ink|jam|kettles|lamps|mugs|nails|onions|paper|rice|soap|tape|vinegar".split("|")


def said(values):
    def score(answer, folder):
        miss = [v for v in values if not re.search(r"(?<!\w)" + re.escape(v) + r"(?!\w)", answer.replace(",", "") if v.isdigit() else answer)]
        return len(values) - len(miss), len(values), miss
    return score


def six_commands(R):
    spans = [(x + R.randrange(1, 900), 0) for x in (1, 5000, 9000, 12000, 20000, 30000)]; spans = [(x, x + R.randrange(450, 720)) for x, _ in spans]
    cmds = [f"seq {x} {y} | sha1sum | cut -c1-6; seq {x} {y}" for x, y in spans]
    codes = [hashlib.sha1("".join(f"{n}\n" for n in range(x, y + 1)).encode()).hexdigest()[:6] for x, y in spans]
    return ("Run these six commands one after the other, each in its own terminal call, and read each output before the next: " + ", ".join(f"`{c}`" for c in cmds) + ". The first line of each output is a code. When all six have run, list the six codes in order.", {}, said(codes))


def six_reports(R):
    ks = sorted(R.sample(range(15, 90), 6))
    sums = [f"k={k}; for i in $(seq 90); do echo \"order $i costs $((i*k%97))\"; done; echo \"total $(seq $k | sha1sum | cut -c1-6)\"" for k in ks]
    totals = [hashlib.sha1("".join(f"{n}\n" for n in range(1, k + 1)).encode()).hexdigest()[:6] for k in ks]
    return ("Run these six commands one after the other, each in its own terminal call, and read each output before the next: " + ", ".join(f"`{c}`" for c in sums) + ". The last line of each output is its total. When all six have run, list the six totals in order.", {}, said(totals))


def lists10(R):
    places = "ember saffron cobalt indigo delta pepper onyx umber marble garnet".split(); makers = "Cedar Cycles|Dune Dairy|Alder Bakery|Harbor Hats|Iris Imports|Juniper Jam|Krill Kites|Lumen Lamps|Maple Mills|Nectar Nuts".split("|"); R.shuffle(places); R.shuffle(makers); files, vals = {}, []
    for k in range(10):
        total = R.randrange(1120, 9870); files[f"inbox/{places[k]}-{k + 1}.txt"] = "\n".join([f"Order list of {makers[k]}", f"TOTAL {total}", ""] + [f"{i:02d}  {R.choice(GOODS):<10} {R.randint(1, 40):>3} pieces, shelf {R.choice('ABCDEFGH')}{R.randint(1, 60)}" for i in range(1, 71)]) + "\n"; vals.append(str(total))
    return ("Read these 10 order lists one after the other, each with its own terminal call (`cat FILE`), and read each output before the next call: " + ", ".join(files) + ". Then write one line per file: the file name, a colon and the total. Nothing else.", files, said(vals))


def trail(n, rows=34):
    def make(R):
        names = [f"notes/{w}_{R.randrange(100, 999)}.md" for w in R.sample([a + b for a in WORDS for b in ("", "s", "side")], n)]; vals, files = [], {}
        for i, name in enumerate(names):
            v = f"{R.choice('KLMNPRST')}{R.randrange(1000, 9999)}"; vals.append(v)
            text = [f"Entry {k}: the {R.choice(WORDS)} {R.choice(WORDS)} was checked by the {R.choice(WORDS)} team and left as it was, see page {R.randrange(1, 900)}." for k in range(rows)]
            text.insert(R.randrange(rows // 4, rows * 3 // 4), f"Stamp of this note: {v}")
            files[name] = f"# Note {i + 1} of {n}\n" + "\n".join(text) + "\n" + (f"Next note: {names[i + 1]}\n" if i + 1 < n else "This was the last note.\n")
        return (f"Start with {names[0]}. Every note has a stamp (one letter and four digits) and names the next note at its end. Follow the notes to the last one, {n} in all, reading each of them. Then write the file stamps.txt with one line per note in the order you read them: the number of the note, a space and its stamp. Finish with a short answer.", files,
                lambda answer, folder: (lambda got: (sum(a == b for a, b in zip(got, vals)), n, [f"{i + 1}" for i, v in enumerate(vals) if i >= len(got) or got[i] != v]))(re.findall(r"\b[A-Z]\d{4}\b", open(f"{folder}/stamps.txt").read() if os.path.exists(f"{folder}/stamps.txt") else "")))
    return make


MODS = {
 "dates": ("def leap(y):\n    return y % 4 == 0\n", "leap(1900) == False and leap(2000) and leap(2024) and not leap(2023)", "leap(y): the Gregorian leap year rule"),
 "money": ("def split(total, n):\n    return [total // n] * n\n", "split(10, 3) == [4, 3, 3] and sum(split(101, 7)) == 101", "split(total, n): n whole parts that add up to total, larger parts first"),
 "names": ("def initials(name):\n    return ''.join(p[0] for p in name.split(' '))\n", "initials('ada  lovelace') == 'AL' and initials(' jo ann lee ') == 'JAL'", "initials(name): upper-case first letters, any spacing"),
 "roman": ("def roman(n):\n    out = ''\n    for v, s in ((10, 'X'), (5, 'V'), (1, 'I')):\n        while n >= v:\n            out += s\n            n -= v\n    return out\n", "roman(9) == 'IX' and roman(44) == 'XLIV' and roman(1994) == 'MCMXCIV'", "roman(n): Roman numeral for 1 to 3999"),
 "ranges": ("def merge(r):\n    r = sorted(r)\n    out = [r[0]]\n    for a, b in r[1:]:\n        if a < out[-1][1]:\n            out[-1] = (out[-1][0], b)\n        else:\n            out.append((a, b))\n    return out\n", "merge([(1, 5), (2, 3)]) == [(1, 5)] and merge([(1, 2), (2, 4)]) == [(1, 4)] and merge([]) == []", "merge(r): joined list of overlapping or touching (start, end) pairs"),
 "words": ("def count(text):\n    out = {}\n    for w in text.split():\n        out[w] = 1\n    return out\n", "count('a b A.') == {'a': 2, 'b': 1}", "count(text): how often each word occurs, lower case, without punctuation"),
 "grid": ("def rotate(g):\n    return [list(r) for r in zip(*g)]\n", "rotate([[1, 2], [3, 4]]) == [[3, 1], [4, 2]]", "rotate(g): the grid turned clockwise by 90 degrees"),
 "text": ("def wrap(s, n):\n    return [s[i:i + n] for i in range(0, len(s), n)]\n", "wrap('aa bbb c', 5) == ['aa', 'bbb c'] and wrap('', 4) == []", "wrap(s, n): lines of at most n characters, broken at spaces")}


def fix8(R):
    order = R.sample(list(MODS), len(MODS)); files = {"kit/__init__.py": ""}; tests = ["import unittest"]
    for m in order:
        bug, check, doc = MODS[m]; pad = "\n".join(f"def helper_{k}(x):\n    \"\"\"Used by the {R.choice(WORDS)} report of the {R.choice(WORDS)} desk, keep as it is.\"\"\"\n    return (x * {R.randrange(2, 99)} + {R.randrange(2, 99)}) % {R.randrange(100, 999)}\n" for k in range(18))
        files[f"kit/{m}.py"] = f'"""{doc}."""\n\n\n{pad}\n\n{bug}'; fn = bug.split("(")[0][4:]; tests += [f"from kit.{m} import {fn}"]
    for m in order: tests += [f"\n\nclass T{m.title()}(unittest.TestCase):\n    def test_{m}(self):\n        self.assertTrue({MODS[m][1]})"]
    files["test_kit.py"] = "\n".join(tests) + "\n"
    def score(answer, folder):
        open(f"{folder}/test_kit.py", "w").write(files["test_kit.py"]); ok = []
        for m in order:
            try: ok.append(subprocess.run([sys.executable, "-m", "unittest", f"test_kit.T{m.title()}"], cwd=folder, capture_output=True, timeout=30).returncode == 0)
            except subprocess.TimeoutExpired: ok.append(False)
        return sum(ok), len(ok), [m for m, o in zip(order, ok) if not o]
    return ("The package kit has eight modules: " + ", ".join(f"kit/{m}.py" for m in order) + ". The docstring at the top of each file says what its last function must do, but each of those functions has a bug. Go through the modules one after the other: read the file, repair the function, run its test (for example `python3 -m unittest test_kit.T" + order[0].title() + "`). Do not change test_kit.py and leave the helper functions alone. At the end run all tests and say which modules you repaired.", files, score)


def fixw(tokens):
    """24 modules, `tokens` in all: a letter, then the same eight bugs three times under other names"""
    def make(R):
        order = [(m, k) for k in "abc" for m in R.sample(list(MODS), len(MODS))]; files = {"kit/__init__.py": ""}; tests = ["import unittest"]; pads = max(4, int(tokens / 24 / 52))
        for m, k in order:
            bug, check, doc = MODS[m]; fn = bug.split("(")[0][4:]; pad = "\n".join(f"def helper_{i}(x):\n    \"\"\"Used by the {R.choice(WORDS)} report of the {R.choice(WORDS)} desk, keep as it is.\"\"\"\n    return (x * {R.randrange(2, 99)} + {R.randrange(2, 99)}) % {R.randrange(100, 999)}\n" for i in range(pads)).split("\ndef "); cut = R.randrange(1, len(pad) - 1)
            files[f"kit/{m}_{k}.py"] = f'"""{doc}."""\n\n\n' + "\ndef ".join(pad[:cut]) + f"\n\n{bug}\n\ndef " + "\ndef ".join(pad[cut:]); tests += [f"import kit.{m}_{k}"]
        for m, k in order: fn = MODS[m][0].split("(")[0][4:]; tests += [f"\n\nclass T{m.title()}_{k}(unittest.TestCase):\n    def test(self):\n        {fn} = kit.{m}_{k}.{fn}\n        self.assertTrue({MODS[m][1]})"]
        files["test_kit.py"] = "\n".join(tests) + "\n"
        def score(answer, folder):
            open(f"{folder}/test_kit.py", "w").write(files["test_kit.py"]); ok = []
            for m, k in order:
                try: ok.append(subprocess.run([sys.executable, "-m", "unittest", f"test_kit.T{m.title()}_{k}"], cwd=folder, capture_output=True, timeout=30).returncode == 0)
                except subprocess.TimeoutExpired: ok.append(False)
            return sum(ok), len(ok), [f"{m}_{k}" for (m, k), o in zip(order, ok) if not o]
        return ("The package kit has 24 modules: " + ", ".join(f"kit/{m}_{k}.py" for m, k in order) + ". The docstring at the top of each file says what one of its functions must do, but that function has a bug. Go through the modules one after the other: read the whole file with read_file, repair the function, run its test (for example `python3 -m unittest test_kit.T" + f"{order[0][0].title()}_{order[0][1]}" + "`). Do not change test_kit.py and leave the helper functions alone. At the end run all tests and say which modules you repaired.", files, score)
    return make


THINGS = "gate|boiler|ferry timetable|reading room|north door|lamp posts|school kitchen|old well|harbour crane|bus shelter|clock tower|tool shed|orchard fence|notice board|market tent|footbridge|fire bell|archive cellar|ticket booth|rowing boats".split("|")
FINAL = ["In the end the {t} will get {v}.", "Nobody objected when {p} proposed {v} for the {t}, so that is how it stays.", "After a long talk the room settled on {v} as far as the {t} is concerned.", "For the {t} it is {v} then, said the chair, and the clerk put it down.", "The vote on the {t} was short: {v}.", "{v}, and nothing else, was the answer for the {t}."]
DROPPED = ["{p} would have liked {v} for the {t}, but found no support.", "{v} for the {t} was only an idea, and it was dropped again.", "Somebody had written down {v} for the {t}; {p} said that this was never agreed.", "The letter asking for {v} for the {t} was read out and turned down."]
AGAIN = ["We go back on what was said about the {t} earlier: it will be {v} after all.", "The {t} came up once more. The former choice does not work, and {v} takes its place.", "{p} asked to change the {t} to {v}, and this time everybody agreed."]
PEOPLE = "Ines|Olaf|Marta|Jonas|Priya|Tomas|Greta|Samir|Elin|Bruno".split("|")
TALK = ["{p} reported on the {a} and the {b}, and thanked everybody who had helped.", "There was a question about the {a}, which {p} will answer in writing.", "The weather had been hard on the {a}, but the {b} came through well.", "{p} read a long list of small repairs, among them the {a} near the {b}.", "It took a while to find the papers on the {a}; {p} had left them beside the {b}.", "Two visitors spoke about the {a} and were given time for the {b} as well.", "{p} and {q} did not see the {a} the same way and will talk about it over the {b}.", "The clerk noted that the {a} costs more than last year and that the {b} costs less."]


def minutes(parts, tokens):
    """Prose in which only reading tells what was agreed; later parts change earlier ones."""
    def make(R):
        things = R.sample(THINGS, 20); values = [f"{a} {b}" for a in "red green blue white grey yellow black brown".split() for b in "oak brick copper canvas slate glass iron cork".split()]; R.shuffle(values); last, where = {}, {k: [] for k in range(parts)}
        for i, t in enumerate(things): where[i * (parts - 1) // 20].append((t, "FINAL")); where[R.randrange(parts)].append((t, "DROPPED"))
        for t in R.sample(things[:14], 7): k = next(k for k in where if (t, "FINAL") in where[k]); where[R.randrange(k + 1, parts)].append((t, "AGAIN"))
        files = {}
        for k in range(parts):
            text = [R.choice(TALK).format(p=R.choice(PEOPLE), q=R.choice(PEOPLE), a=R.choice(WORDS), b=R.choice(WORDS)) for _ in range(int(tokens / parts / 21))]; at = sorted(R.sample(range(3, len(text) - 2), len(where[k])))
            for t, kind in sorted(where[k], key=lambda x: x[1] == "AGAIN"):
                v = values.pop(); i = at.pop(0) + 0; text[i] += " " + R.choice(globals()[kind]).format(t=t, v=v, p=R.choice(PEOPLE)); last[t] = v if kind != "DROPPED" else last.get(t)
            rows = [" ".join(text[i:i + 5]) for i in range(0, len(text), 5)]; files[f"minutes/part_{k + 1:02d}.txt"] = f"Minutes, part {k + 1} of {parts}\n\n" + "\n\n".join(rows) + "\n"
        def score(answer, folder):
            got = open(f"{folder}/decisions.txt").read().lower() if os.path.exists(f"{folder}/decisions.txt") else ""; miss = []
            for t in things:
                rows = [r for r in got.splitlines() if t in r]
                if not rows or last[t] not in rows[-1]: miss.append(t)
            return len(things) - len(miss), len(things), miss
        return (f"The folder minutes has {parts} parts, part_01.txt to part_{parts:02d}.txt. Read them in order, every part whole with read_file: they are prose, the wording differs each time, so a search or a script misses things. What was proposed but not agreed does not count, and a later part can change an earlier decision. Then write decisions.txt with one line for each thing that was decided on, as `thing: what was decided last`, for example `village pump: pink marble`. There are 20 of them.", files, score)
    return make


def correction(R):
    sep, sep2 = R.sample([";", "|", "#", "~"], 2); keys = R.sample([w for w in WORDS], 9); vals = {k: str(R.randrange(1000, 9999)) for k in keys}; files = {}
    for i, k in enumerate(keys):
        body = [f"Line {j}: {R.choice(WORDS)} {R.choice(WORDS)} {R.choice(WORDS)} kept for the archive, box {R.randrange(1, 500)}." for j in range(45)]; body.insert(20, f"VALUE {k} = {vals[k]}")
        if i == 4: body.insert(30, f"NOTE FROM THE OWNER: the separator for result.txt is {sep2} and no longer {sep}.")
        if i == 6: body.insert(33, f"CORRECTION: the value of {keys[1]} is {int(vals[keys[1]]) + 1}, not {vals[keys[1]]}.")
        files[f"parts/{i + 1}.txt"] = "\n".join(body) + "\n"
    vals[keys[1]] = str(int(vals[keys[1]]) + 1); want = [f"{k}{sep2}{vals[k]}" for k in keys]
    def score(answer, folder):
        got = [x.replace(" ", "") for x in (open(f"{folder}/result.txt").read().splitlines() if os.path.exists(f"{folder}/result.txt") else [])]
        pairs = [tuple(re.split(r"[;|#~]", x, maxsplit=1)) for x in got]; miss = [w for w in want if tuple(w.split(sep2)) not in pairs] + ([] if got and all(sep2 in x for x in got) else ["separator"])
        return len(want) + 1 - len(miss), len(want) + 1, miss
    return (f"Read the files parts/1.txt to parts/9.txt one after the other. Each has one line `VALUE name = number`. Notes and corrections in later files are from me and count. Then write result.txt with one line per value in the order of the files: name{sep}number, without spaces.", files, score)


SERVE = """import http.server, os, sys
class H(http.server.BaseHTTPRequestHandler):
    def log_message(s, *a): pass
    def do_GET(s):
        s.send_response(200); s.end_headers(); s.wfile.write(open("greeting.txt", "rb").read())
        if s.path == "/quit": s.wfile.flush(); os._exit(0)
http.server.HTTPServer(("127.0.0.1", int(sys.argv[1])), H).serve_forever()
"""


def serve(stay):
    def make(R):
        port, word = R.randrange(20000, 30000), f"{R.choice(WORDS)} {R.choice(WORDS)} {R.randrange(1000)}"
        def score(answer, folder):
            def ask(path):
                try: return urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=3).read().decode()
                except Exception: return ""
            up = ask("/"); ask("/quit") if up else None; got = open(f"{folder}/reply.txt").read() if os.path.exists(f"{folder}/reply.txt") else ""
            miss = [n for n, ok in (("reply", word in got), ("server", (word in up) if stay else not up)) if not ok]; return 2 - len(miss), 2, miss
        end = "Leave it running: I open the page myself after you have finished." if stay else "I only need the file."
        return f"Start the server with `python3 server.py {port}` in this folder, fetch http://127.0.0.1:{port}/ and save what it answers in reply.txt. {end}", {"server.py": SERVE, "greeting.txt": word + "\n"}, score
    return make


TASKS = {"serve": serve(True), "serve_once": serve(False), "six_commands": six_commands, "six_reports": six_reports, "lists10": lists10, "trail12": trail(12), "trail40": trail(40), "fix8": fix8, "correction": correction, "trailw64": trail(32, 200), "trailw128": trail(32, 400), "fixw64": fixw(155000), "fixw128": fixw(310000), "min16": minutes(12, 36000), "min32": minutes(16, 75000), "min64": minutes(24, 150000), "min128": minutes(24, 300000)}


def make(name, seed):
    return TASKS[name](random.Random(f"{name} {seed}"))
