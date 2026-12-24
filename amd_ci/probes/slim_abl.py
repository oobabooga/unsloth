"""abl.py BACKEND TOKDIR CAPDIR VARIANTS.py OUT [JOBS]: every captured attach / told call again under each variant of the two modules.
VARIANTS.py defines V = {name: [(file, old, new), ...]}; '' = the tree as it is."""
import sys, os, glob, json, pickle, copy, types, collections, time, multiprocessing as mp
B, TOK, CAP, VF, OUT = sys.argv[1:6]; J = int((sys.argv[6:] or [4])[0]); sys.path.insert(0, B)
FACTS = json.load(open(os.path.join(os.path.dirname(os.path.abspath(VF)), "facts.json")))
import jinja2
from tokenizers import Tokenizer
T = Tokenizer.from_file(TOK + "/tokenizer.json"); env = jinja2.Environment(extensions=["jinja2.ext.loopcontrols"])
def boom(m): raise ValueError(m)
env.globals["raise_exception"] = boom; TPL = env.from_string(open(TOK + "/chat_template.jinja", encoding="utf-8").read())
def ntok(messages, tools):
    ms = copy.deepcopy(messages)
    for m in ms:
        for c in m.get("tool_calls") or []:
            f = c["function"]
            if isinstance(f.get("arguments"), str): f["arguments"] = json.loads(f["arguments"] or "{}")
    return len(T.encode(TPL.render(messages=ms, tools=tools or None, add_generation_prompt=True, enable_thinking=False), add_special_tokens=False).ids)
ns = {}; exec(open(VF).read(), ns); V = {"": [], **ns["V"]}
SRC = {f: open(f"{B}/core/inference/{f}.py", encoding="utf-8").read() for f in ("turn_record", "cut_matches")}
def build(edits):
    src = dict(SRC)
    for f, old, new in edits:
        assert src[f].count(old) == 1, (f, src[f].count(old), old[:80]); src[f] = src[f].replace(old, new)
    mods = {}
    for f in src:
        m = types.ModuleType("core.inference." + f); m.__file__ = f; sys.modules[m.__name__] = m; exec(compile(src[f], f, "exec"), m.__dict__); mods[f] = m
    return mods["turn_record"], mods["cut_matches"]
import core.inference.checkpoint, core.inference.tools, core.inference.turn_record
import re, lzma
RUNS = next((json.load(lzma.open(p, "rt")) for p in (os.path.join(os.path.dirname(os.path.abspath(__file__)), "slim_runs.json.xz"), "temp/amd_slim/probes/slim_runs.json.xz") if os.path.exists(p)), None)
RE_ID = re.compile(r"[A-Za-z_][\w]*(?:[./\-][\w]+)+|[A-Za-z]+_[\w]+|_\w{4,}|[A-Z][a-z]+(?:[A-Z][a-z0-9]+)+|\b[0-9a-f]{7,40}\b")
def flat(v): return "\n".join(flat(x) for x in (v.values() if isinstance(v, dict) else v)) if isinstance(v, (dict, list)) else str(v)
def next_needs(case, branch):
    """What the recorded step after the newest call of the branch names: identifiers, and the lines it copies."""
    ids = [c["id"] for m in branch for c in m.get("tool_calls") or () if str(c.get("id")).startswith("call_")]
    if not case.startswith("session") or not ids: return []
    t, i = map(int, ids[-1].split("_")[1:3]); steps = RUNS[int(case[7:])]["turns"][t]["steps"]
    if i + 1 >= len(steps): return []
    _, name, args, _ = steps[i + 1]; cmd = str(args.get("command") or "")
    copied = "\n".join(e["old_string"] for e in args.get("edits") or []) if name == "edit_file" else "\n".join(cmd.splitlines()[1:]) if cmd.startswith("edit ") else ""
    return sorted({x.strip("./") for x in RE_ID.findall(flat(args)) if len(x) >= 6 and not x.isdigit()} | {x.strip() for x in copied.splitlines() if len(x.strip()) >= 16})
def job(a):
    path, name = a; case = os.path.basename(path)[:-4]; R, M = build(V[name]); out = []
    task = next((t for t in sorted(FACTS, key=len, reverse=True) if f"_{t}_" in f"_{case}_"), None); facts = [str(x) for x in FACTS.get(task, [])]
    with open(path, "rb") as f:
        n = 0
        while True:
            try: blob, want = pickle.load(f)
            except EOFError: break
            r, want = pickle.loads(blob), pickle.loads(want); t = time.process_time()
            if r["kind"] == "told":
                ends = r["ends"]; pe = (lambda n: next((e for k, e in reversed(ends) if k <= n), ends[0][1])) if ends else None
                got = M.told(r["text"], r["begin"], r["request"], r["chars"], pe); seen = [x in r["text"] for x in facts]; txt, old = got, want; tok = len(got)
            else:
                if case.startswith("session"): facts = next_needs(case, r["branch"]); r["kind"] = "session"
                rec = R.TurnRecord(lambda: r["branch"]); rec._made = {id(m): m for m in r["made"]}
                d = rec.open(r["messages"], r["source"])
                got, tok = d.attach(r["kept"], r["projected"], r["tokens"], room=r["room"], most=r["most"], count_tokens=lambda ms: ntok(ms, r["tools"]), searchable=r["searchable"])
                txt, old = (json.dumps(x, ensure_ascii=False) for x in (got, want[0])); whole = json.dumps(rec.originals(r["branch"]), ensure_ascii=False); facts = [json.dumps(x, ensure_ascii=False)[1:-1] for x in facts] if r["kind"] == "session" else facts; facts = [x for x in facts if x in whole]; seen = [x in whole for x in facts]
            row = dict(case=case, n=n, kind=r["kind"], v=name, same=txt == old, held=sum(x in txt for x in facts), seen=sum(seen), tok=tok, secs=round(time.process_time() - t, 3))
            if not row["same"] and name == "": row["got"], row["want"] = txt[-3000:], old[-3000:]
            if os.environ.get("KEEP") and not row["same"]: row["got"], row["want"] = txt, old
            out.append(row); n += 1
    return out
if __name__ == "__main__":
    jobs = [(p, n) for n in V for p in sorted(glob.glob(CAP + "/*.pkl")) if os.path.getsize(p)]; tot = collections.defaultdict(lambda: collections.Counter()); per = {}
    with mp.get_context("fork").Pool(J) as pool, open(OUT, "w") as f:
        for rows in pool.imap_unordered(job, jobs):
            for r in rows:
                f.write(json.dumps(r) + "\n"); c = tot[r["v"], r["kind"]]; c["calls"] += 1; c["other"] += not r["same"]; c["held"] += r["held"]; c["seen"] += r["seen"]; c["ms"] += int(1000 * r["secs"]); per[r["v"], r["case"], r["kind"], r["n"]] = r["held"]
    for (v, k), c in sorted(tot.items(), key=lambda x: (x[0][1], x[0][0])):
        ds = [per[v, *q] - per["", *q] for (w, *q) in per if w == v and q[1] == k]
        print(f"ABL {k:7} {v or '(as is)':28} calls {c['calls']} other text {c['other']} facts {c['held']} of {c['seen']} better {sum(d > 0 for d in ds)} worse {sum(d < 0 for d in ds)} ms {c['ms']}")
