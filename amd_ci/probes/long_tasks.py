"""A long request whose rules stand at its end, and enough reading that the chat is compacted in between."""
import random
WHO = "Anna Boris Carla David Elena Frank Greta Henry Irina Jonas Karin Lukas Maria Nils Olga Peter".split()
THING = "garden chairs,desk lamps,water bottles,bike helmets,kitchen scales,camping stoves,wall clocks,rain jackets".split(",")
SMALL = ["{w} called about the {t} and wanted to know when the truck comes.", "We checked the shelf again and found two boxes of {t} with a torn label.", "{w} says the invoice for the {t} went to the old address.", "The driver was late, so {w} put the {t} into the small room.", "Nobody answered at the supplier of the {t}; {w} will try again tomorrow.", "{w} asked for a photo of the {t}, and we sent three of them.", "The price list for the {t} is out of date, {w} has the new one.", "It rained all day and {w} covered the {t} with a sheet."]
TALK = ["{w}: the last list was hard to use, because the numbers were copied from the wrong place.", "{w}: please take the time to read, a quick look was not enough last month.", "{w}: I still think that the printed version is easier for the {t} team.", "{w}: the meeting about the {t} moves to Thursday.", "{w}: we had a long talk with the supplier of the {t}, nothing new there.", "{w}: the office will be closed on Friday afternoon."]
def make(seed, ctx):
    r = random.Random(f"long{seed}"); n, size = 10, int(ctx * 0.9 * 4.2 / 10); files, want = {}, {}
    code = f"{r.choice('KRTVX')}{r.randrange(1000, 9999)}"; draft = r.randrange(3, 8)
    for i in range(1, n + 1):
        a, b, c = (f"{r.randrange(10, 99)}-{r.randrange(1000, 9999)}" for _ in range(3)); w, t = r.choice(WHO), r.choice(THING); s = lambda: r.choice(SMALL).format(w=r.choice(WHO), t=r.choice(THING)); ls = []
        while sum(map(len, ls)) < size: ls.append(" ".join(s() for _ in range(3)))
        k = len(ls); ls[k // 5] += f" {w} first ordered the {t} as {a}."; ls[k // 2] += f" The order {a} was wrong, so {w} now wants {b} in its place."; ls[k * 4 // 5] += f" In the end {w} gave back {c if r.random() < .5 else b} and kept {b if 'gave back ' + c in ls[-1] else c}."
        last = ls[k * 4 // 5].rsplit("and kept ", 1)
        if last[0].rstrip().endswith(last[1].rstrip(".")): ls[k * 4 // 5] = last[0] + "and kept " + (c if last[1].startswith(b) else b) + "."
        kept = ls[k * 4 // 5].rsplit("and kept ", 1)[1].rstrip("."); files[f"notes_{i:02}.txt"] = "\n\n".join(ls) + "\n"
        if i != draft: want[f"notes_{i:02}.txt"] = kept.replace("-", "")
    talk = []
    while sum(map(len, talk)) < 6000: talk.append(r.choice(TALK).format(w=r.choice(WHO), t=r.choice(THING)))
    q = f"""We need the list of the orders that our customers kept. The folder holds {n} files, notes_01.txt to notes_{n:02}.txt. In each of them a customer changes an order a few times, and near the end stands which order number the customer kept. Read the files one after the other with read_file, each of them whole, and write a line to orders.txt as soon as you know it.

This is what was said about it in the team chat:

""" + "\n".join(talk) + f"""

Now the rules for orders.txt:
- one line for each file, in the form notes_01.txt: NUMBER
- write the numbers without the dash, so 12-3456 becomes 123456
- notes_{draft:02}.txt is only a draft, leave it out of the list
- the very last line must be CHECKED {code}
- do not change the notes files"""
    return q, files, dict(want=want, code=code, draft=f"notes_{draft:02}.txt")
def judge(text, w):
    ls = [l.strip() for l in text.splitlines() if l.strip()]; got = {}
    for l in ls:
        if ":" in l: k, v = l.split(":", 1); got[k.strip()] = v.strip()
    numbers = sum(got.get(k, "").replace("-", "") == v for k, v in w["want"].items())
    rules = dict(dash=bool(got) and not any("-" in v for v in got.values()), draft=bool(got) and w["draft"] not in got, code=bool(ls) and ls[-1] == "CHECKED " + w["code"])
    return numbers, rules
if __name__ == "__main__":
    for s in range(200):
        q, f, w = make(s, 16384)
        for k, v in w["want"].items(): x = f[k].split("In the end ")[1].split(".")[0]; a, b = x.split("gave back ")[1].split(" and kept "); assert a != b and b.replace("-", "") == v, x
    print(len(q), sum(map(len, f.values())), q[-500:], w, judge("\n".join(f"{k}: {v}" for k, v in w["want"].items()) + "\nCHECKED " + w["code"], w))
