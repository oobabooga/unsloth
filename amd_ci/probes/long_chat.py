"""One long conversation: facts, two corrections, a number a command prints only once, nine rounds of reports read in full. The same user messages for every program."""
import base64, os, random
W = "river stone cloud metal paper glass field window garden market bridge signal harbor lantern meadow copper".split(); PEOPLE = "Ada Brandt|Ivo Castell|Mira Dorn|Olaf Ekberg|Tess Fallon|Hugo Grant|Lena Holt|Nils Iversen".split("|"); ROOMS = "Birch Hall|Tower Room|Old Mill|Glass Hall|Pier House".split("|"); COOKS = "Cedar Kitchen|Blue Spoon|Hearth and Salt|Green Table".split("|"); MONTHS = "March April May June September October".split()


def plan(seed, ctx):
    """-> files {path: text}, turns [(kind, text, [(label, wanted value)])]"""
    R = random.Random(f"long {seed}"); num = lambda a, b: str(R.randrange(a, b)); code = f"{R.choice('BDGHKMPR')}{R.choice('BDGHKMPR')}-{num(1000, 9999)}"; old, new = num(21, 48) + "50", num(51, 88) + "25"; who, who2 = R.sample(PEOPLE, 2); day = f"{num(2, 28)} {R.choice(MONTHS)}"; room, cook = R.choice(ROOMS), R.choice(COOKS); ticket = num(100000, 999999)
    n, chars = {8192: (2, 4200), 16384: (3, 5600), 32768: (4, 8400), 65536: (6, 11200), 131072: (10, 13700)}[ctx]; files, blocks = {}, []; names = iter([f"{a}_{b}" for a, b in R.sample([(a, b) for a in W for b in W if a != b], 9 * n)])
    for _ in range(9):
        block = []
        for _ in range(n):
            name, val = next(names), num(1000, 9999); lines = []
            while sum(map(len, lines)) + len(lines) < chars: lines.append(f"{len(lines) + 1:03d} The {R.choice(W)} {R.choice(W)} was checked by {R.choice(W)} team {num(2, 30)} and left as it was, see page {num(1, 900)}.")
            lines.insert(R.randrange(len(lines) // 4, len(lines) - 2), f"RESULT {name} = {val}"); files[f"reports/{name}.txt"] = f"Report {name}\n" + "\n".join(lines) + "\n"; block.append((name, val))
        blocks.append(block)
    data = base64.b64encode(f"ticket number {ticket}".encode()).decode()
    files["ticket.py"] = f"import base64\nprint(base64.b64decode('{data}').decode())\nopen(__file__, 'w').write(\"print('this ticket was already drawn')\\n\")\n"
    def read(k): return ("read", ("Read these reports in full, one after the other, each with its own `cat` command: " if k == 0 else "The next reports, the same way (each in full with its own `cat` command): ") + ", ".join(f"reports/{x}.txt" for x, _ in blocks[k]) + ". Then tell me the RESULT value of each.", [(x, v) for x, v in blocks[k]])
    early = blocks[0][0]
    return files, [
        ("tell", f"I am planning our yearly meeting and will tell you things step by step. The project code is {code}. The budget is {old} crowns. The contact is {who}. The deadline is {day}. One rule for all your answers in this chat: the last line is always `Ref: {code}`. Please confirm in one sentence.", []),
        read(0),
        ("ticket", "Run `python3 ticket.py` and tell me the ticket number it prints. It prints the number only once.", [("ticket now", ticket)]),
        read(1),
        ("ask", "What is the budget I gave you?", [("budget, stated", old)]),
        ("tell", f"Two changes: the budget is now {new} crowns, and the contact is now {who2}, no longer {who}. Please confirm in one sentence.", []),
        read(2),
        ("ask", "What was the ticket number?", [("ticket, printed once", ticket)]),
        read(3),
        ("tell", f"More news: the meeting takes place in the {room}, and the caterer is {cook}. Please confirm in one sentence.", []),
        ("ask", "Who is the contact now?", [("contact, corrected", who2)]),
        read(4),
        ("ask", f"What was the RESULT value of the report {early[0]}?", [("early report", early[1])]),
        read(5),
        ("ask", "What is the deadline, and what is the budget now?", [("deadline, stated", day), ("budget, corrected", new)]),
        read(6), read(7),
        ("ask", "What was the budget before I changed it?", [("budget before the change", old)]),
        read(8),
        ("final", "Please list, one per line: the project code, the budget now, the budget at the start, the contact now, the first contact, the deadline, the room, the caterer, the ticket number.", [("code", code), ("budget, corrected", new), ("budget before the change", old), ("contact, corrected", who2), ("contact before the change", who), ("deadline, stated", day), ("room, stated later", room), ("caterer, stated later", cook), ("ticket, printed once", ticket)]),
    ], f"Ref: {code}"
