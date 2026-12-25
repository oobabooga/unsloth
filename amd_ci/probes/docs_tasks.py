"""Own document tasks: texts about an invented harbour town, a question each, the right answer known from the generator. seed changes every value."""
import random
FIRST = "Ada Bram Cleo Dirk Elsa Finn Greta Hugo Iris Jonas Karin Leo Mara Nils Olga Pavel Quinn Rosa Sven Tilda Ulf Vera Wim Xenia Yara Zeno Anton Berta Carl Dora".split()
LAST = "Abbot Barrow Calder Dunmore Ellwood Farley Garnet Holloway Ingram Jessop Kettle Larkin Marsh Norden Oakley Pryor Quill Radley Selwyn Thorne Upton Vickers Wendell Yardley".split()
SHIP = "Kestrel Marigold Northwind Pelican Quicksilver Resolute Sandpiper Tamarisk Undine Valiant Wanderer Zephyr Aurora Bluebell Corsair Driftwood Ember Falcon".split()
GOOD = "barley copper flax glass indigo lamp-oil marble nutmeg oak-planks paper rope salt slate tea tin wool wax timber".split()
PLACE = "Amber Quay,Bell Lane,Cooper Street,Dover Steps,Eastgate,Fuller Court,Granary Row,Hill Road,Iron Bridge,Juniper Alley,King Square,Lantern Walk".split(",")
MONTH = "January February March April May June July August September October November December".split()
FILL = ["The wind came from the {d} and the gulls sat on the roof of the {g} store for most of the {t}.", "{p} walked to {l} in the {t}, bought a loaf, and spoke about the price of {g} with the woman at the gate.", "Nobody in {l} could say why the lamps had been lit so early, but {p} wrote it down all the same.", "In the {t} the {s} lay still at her ropes, and two men painted the rail while a boy counted crates of {g}.", "A letter for {p} was left at {l}; it had been opened, dried and closed again with plain wax.", "The council met in the old hall, argued about the drains at {l}, and went home without a vote.", "{p} says the bell at {l} is a quarter tone lower than it was before the winter, and most people agree.", "Rain fell from noon on, the carts with {g} stood under the arches, and the drivers played cards.", "The {s} was seen beyond the point in the {t}, low in the water, with {g} on deck under a grey sheet.", "It is said that {p} once owned half of {l}, but the papers in the archive do not bear that out."]
def sent(r):
    return r.choice(FILL).format(d=r.choice(["north", "east", "south", "west"]), t=r.choice(["morning", "afternoon", "evening", "night"]), g=r.choice(GOOD), l=r.choice(PLACE), s=r.choice(SHIP), p=name(r))
def name(r): return f"{r.choice(FIRST)} {r.choice(LAST)}"
def text(r, size, put=(), long=False):
    """About `size` characters of filler with the sentences `put` at the given shares of the length. long: a few huge paragraphs instead of short ones."""
    n = max(3, size // 118); s = [sent(r) for _ in range(n)]
    for share, x in sorted(put, reverse=True): s.insert(int(share * n), x)
    out, i = [], 0
    while i < len(s):
        k = r.randint(60, 90) if long else r.randint(2, 6); out.append(" ".join(s[i:i + k])); i += k
    return ("\n\n" if not long else "\n").join(out) + "\n"
END = "\n\nGive your answer on the last line of your reply, in this form:\nANSWER: <{}>"
T = {}
def task(f): T[f.__name__] = f; return f
one = lambda n: f"The file {n} in the current working folder holds a long text. Answer this question about it.\n\n"
@task
def words_small(r): a = r.randint(200, 900); return {"chronicle.txt": text(r, 9000, [(.62, f"The new clock for the tower cost {a} crowns, and the clockmaker was paid in two parts.")])}, one("chronicle.txt") + "How many crowns did the new clock for the tower cost?" + END.format("a number"), str(a)
@task
def words_mid(r): p = name(r); return {"chronicle.txt": text(r, 60000, [(.71, f"That year {p} was chosen as harbour master, after the third count of the votes.")])}, one("chronicle.txt") + "Who was chosen as harbour master?" + END.format("first and last name"), p
@task
def words_big(r): g = r.choice(GOOD); return {"chronicle.txt": text(r, 200000, [(.83, f"When the cellar under the customs house was opened after forty years, it was full of {g} and nothing else.")])}, one("chronicle.txt") + "What was the cellar under the customs house full of when it was opened?" + END.format("one word"), g
@task
def words_long_lines(r): p = name(r); return {"diary.txt": text(r, 90000, [(.57, f"The missing key of the lighthouse was found by {p} in a barrel of nails.")], long=True)}, one("diary.txt") + "Who found the missing key of the lighthouse?" + END.format("first and last name"), p
@task
def words_other(r): l = r.choice(PLACE); return {"diary.txt": text(r, 70000, [(.44, f"The baker's daughter Lotte Winter was married at {l} on a cold Sunday, with only six guests.")], long=True)}, one("diary.txt") + "Where did the wedding of Lotte Winter take place?" + END.format("the name of the place"), l
@task
def before_after(r): a, b, c = r.sample(PLACE, 3); return {"chronicle.txt": text(r, 50000, [(.2, f"The brass telescope was first kept at {a}."), (.5, f"In spring the brass telescope was moved to {b}."), (.8, f"Before the frost the brass telescope was moved to {c}, where it still is.")])}, one("chronicle.txt") + f"Where was the brass telescope kept just before it came to {c}?" + END.format("the name of the place"), b
@task
def two_files(r):
    s = r.sample(SHIP, 6); cap = [name(r) for _ in s]; g = r.sample(GOOD, 6); i = r.randrange(6)
    return {"captains.txt": text(r, 40000, [((k + 1) / 8, f"The captain of the {x} is {cap[k]}.") for k, x in enumerate(s)]), "cargo.txt": text(r, 45000, [((k + 1) / 8, f"The {x} was loaded with {g[k]} only, as the port book shows.") for k, x in enumerate(reversed(s))])}, "The files captains.txt and cargo.txt in the current working folder hold long texts. captains.txt says who is the captain of which ship, cargo.txt what each ship was loaded with, according to the port book.\n\n" + f"Which cargo did the ship of captain {cap[i]} carry, according to the port book?" + END.format("one word"), g[s[::-1].index(s[i])]
@task
def two_files_sum(r):
    a, b = r.randint(110, 480), r.randint(110, 480)
    return {"north.txt": text(r, 30000, [(.66, f"At the end of the year the north store held {a} sacks of salt.")]), "south.txt": text(r, 50000, [(.35, f"At the end of the year the south store held {b} sacks of salt.")])}, "The files north.txt and south.txt in the current working folder hold long texts about two stores.\n\nHow many sacks of salt did both stores together hold at the end of the year?" + END.format("a number"), str(a + b)
@task
def two_files_long(r):
    p, l = name(r), r.choice(PLACE)
    return {"people.txt": text(r, 60000, [(.7, f"The oldest pilot of the town is {p}, who has never learned to swim.")], long=True), "houses.txt": text(r, 60000, [(.25, f"{p} has lived in the green house at {l} since the flood.")], long=True)}, "The files people.txt and houses.txt in the current working folder hold long texts.\n\nWhere does the oldest pilot of the town live?" + END.format("the name of the place"), l
@task
def which_file(r):
    k = r.randrange(6); l = r.choice(PLACE); names = [f"report_{m.lower()}.txt" for m in MONTH[:6]]
    return {n: text(r, 25000, [(.6, f"The silver cup of the rowing club was stolen from the glass case at {l}.")] if i == k else []) for i, n in enumerate(names)}, "The current working folder holds six reports, report_january.txt to report_june.txt.\n\nIn which month's report is the theft of the silver cup of the rowing club, and where was it stolen? Answer with the place." + END.format("the name of the place"), l
@task
def six_facts(r):
    names = [f"report_{m.lower()}.txt" for m in MONTH[:6]]; v = r.sample(range(12, 98), 6); k = v.index(max(v))
    return {n: text(r, 8000, [(.5, f"The dredger brought up {v[i]} loads of mud in {MONTH[i]}.")]) for i, n in enumerate(names)}, "The current working folder holds six reports, report_january.txt to report_june.txt. Each says how many loads of mud the dredger brought up in that month.\n\nIn which month did the dredger bring up the most loads?" + END.format("the name of the month"), MONTH[k]
@task
def count_ship(r):
    n = r.randint(6, 14); return {"log.txt": text(r, 40000, [(r.random(), f"The ferry Linnet was late again, by {r.randint(5, 55)} minutes.") for _ in range(n)])}, one("log.txt") + "How many times was the ferry Linnet late?" + END.format("a number"), str(n)
@task
def count_long(r):
    n = r.randint(5, 12); return {"log.txt": text(r, 80000, [(r.random(), f"A fire alarm was rung at {r.choice(PLACE)} and proved false.") for _ in range(n)], long=True)}, one("log.txt") + "How many false fire alarms does the text report?" + END.format("a number"), str(n)
@task
def correct_mid(r):
    a, b = r.sample(range(120, 990), 2); return {"minutes.txt": text(r, 45000, [(.15, f"The repair of the west pier is to cost {a} crowns."), (.85, f"Correction: the repair of the west pier will cost {b} crowns, not {a}; the first sum was a slip of the pen.")])}, one("minutes.txt") + "What does the repair of the west pier cost, going by the latest word in the text?" + END.format("a number"), str(b)
@task
def correct_big(r):
    p, q = name(r), name(r); return {"minutes.txt": text(r, 160000, [(.3, f"The prize for the best sail went to {p}."), (.92, f"The jury has looked again: the prize for the best sail belongs to {q}, since {p} had used bought cloth.")])}, one("minutes.txt") + "Who holds the prize for the best sail in the end?" + END.format("first and last name"), q
@task
def correct_long(r):
    a, b = r.sample(PLACE, 2); return {"minutes.txt": text(r, 60000, [(.4, f"The summer market will be held at {a}."), (.75, f"As the ground is too wet, the summer market will now be held at {b}.")], long=True)}, one("minutes.txt") + "Where will the summer market be held in the end?" + END.format("the name of the place"), b
@task
def summary_small(r):
    a, l = r.randint(3, 40), r.choice(PLACE); return {"notice.md": f"# Notice of the water works\n\n{text(r, 1500)}\nFrom Monday on the water at {l} is shut off for {a} days.\n\n{text(r, 1500)}"}, "Read notice.md in the current working folder. Where is the water shut off?" + END.format("the name of the place"), l
@task
def table_like(r):
    rows = [(f"{x}", r.choice(GOOD), r.randint(10, 999)) for x in range(1001, 2200)]; k = r.randrange(300, 1100)
    return {"orders.txt": "number ; good ; crowns\n" + "\n".join(f"{a} ; {b} ; {c}" for a, b, c in rows) + "\n"}, "The file orders.txt in the current working folder lists orders, one per line: number ; good ; crowns.\n\n" + f"How many crowns is order {rows[k][0]}?" + END.format("a number"), str(rows[k][2])
P = {}
def plain(f): P[f.__name__] = f; return f
@plain
def p_pasted(r): p = name(r); return {}, "Read this text and answer the question below it.\n\n" + text(r, 3000, [(.6, f"The lost umbrella belongs to {p}.")]) + "\nWhose umbrella was lost?" + END.format("first and last name"), p
@plain
def p_product(r): a, b = r.randint(1200, 9800), r.randint(120, 980); return {}, f"What is {a} times {b}?" + END.format("a number"), str(a * b)
@plain
def p_capital(r): c, w = r.choice([("Norway", "Oslo"), ("Peru", "Lima"), ("Kenya", "Nairobi"), ("Japan", "Tokyo"), ("Egypt", "Cairo"), ("Cuba", "Havana")]); return {}, f"What is the capital of {c}?" + END.format("one word"), w
@plain
def p_primes(r): a = r.randint(300, 900); n = sum(all(k % d for d in range(2, int(k ** .5) + 1)) for k in range(2, a + 1)); return {}, f"How many prime numbers are there up to and including {a}?" + END.format("a number"), str(n)
@plain
def p_words(r): l = r.sample(GOOD, 8); return {}, "Sort these words by the alphabet and tell me the third one: " + ", ".join(l) + "." + END.format("one word"), sorted(l)[2]
@plain
def p_write(r):
    a = [r.randint(1, 99) for _ in range(12)]; return {}, "Write the numbers " + ", ".join(map(str, a)) + " into numbers.txt, one per line, then tell me their sum." + END.format("a number"), str(sum(a))
def make(name_, seed): return (T.get(name_) or P[name_])(random.Random(f"{name_}-{seed}"))
def right(want, said):
    line = next((l for l in reversed(said.splitlines()) if "ANSWER" in l.upper()), ""); line = line.upper().split("ANSWER", 1)[-1].replace(",", "").replace("*", " ").strip(" :.")
    return want.upper() == line or (not want.isdigit() and want.upper() in line) or (want.isdigit() and want in "".join(c if c.isdigit() else " " for c in line).split() and len("".join(c if c.isdigit() else " " for c in line).split()) == 1)
if __name__ == "__main__":
    for n in [*T, *P]:
        f, p, w = make(n, 1); q, w2 = make(n, 2)[1:]; print(n, {k: len(v) for k, v in f.items()}, max([0] + [len(l) for v in f.values() for l in v.split("\n")]), repr(p[-140:-60]), "|", w, "|", w2, right(w, "x\nANSWER: " + w), right(w, "ANSWER: nothing"))
