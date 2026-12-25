"""pytest plugin: each fault of one line, in a forked child, against the tests that run this line; which of them fail."""
import __future__, ast, collections, importlib, json, os, signal, sys, tempfile, time, traceback
OUT, LINES, JOBS = os.environ["MX_OUT"], json.load(open(os.environ["MX_LINES"])), int(os.environ.get("MX_JOBS", "8")); STEP = int(os.environ.get("MX_STEP", "1"))
FLAGS = __future__.annotations.compiler_flag
class Late(BaseException): pass
def late(*_): raise Late()
def run_item(item, limit, then=None):
    from _pytest.runner import runtestprotocol
    signal.signal(signal.SIGALRM, late); signal.alarm(int(limit)); t = time.time()
    try: rep = runtestprotocol(item, log=False, nextitem=then); bad = any(r.failed for r in rep)
    except BaseException: bad = True
    signal.alarm(0); return bad, time.time() - t
def child(fn, name):
    pid = os.fork()
    if pid: return pid
    try:
        os.setsid(); null = os.open(os.devnull, os.O_WRONLY); os.dup2(null, 1); os.dup2(null, 2)
        json.dump(fn(), open(f"{OUT}/{name}.tmp", "w")); os.replace(f"{OUT}/{name}.tmp", f"{OUT}/{name}.json")
    except BaseException: open(f"{OUT}/{name}.err", "w").write(traceback.format_exc()[-3000:])
    finally: os._exit(0)
def pool(jobs, limit):
    live = {}; jobs = iter(jobs); done = 0; more = True
    while more or live:
        while more and len(live) < JOBS:
            j = next(jobs, None)
            if j is None: more = False; break
            live[child(*j)] = (time.time(), j[1])
        pid, _ = os.waitpid(-1, os.WNOHANG)
        if pid in live: live.pop(pid); done += 1; print("done", done, flush=True) if done % 100 == 0 else None
        elif not pid: time.sleep(.05)
        for p, (t, n) in list(live.items()):
            if time.time() - t > limit:
                open(f"{OUT}/{n}.err", "w").write("killed: too long"); os.killpg(p, signal.SIGKILL); live[p] = (time.time() + 1e6, n)
# ---- faults
class Src:
    def __init__(s, name):
        s.mod = importlib.import_module("core.inference." + name[:-3]); s.name = name; s.raw = open(s.mod.__file__, "rb").read(); s.tree = ast.parse(s.raw); s.at = [0]
        for l in s.raw.split(b"\n"): s.at.append(s.at[-1] + len(l) + 1)
        s.want = {int(k): v for k, v in LINES[name].items()}
    def pos(s, n): return s.at[n.lineno - 1] + n.col_offset, s.at[n.end_lineno - 1] + n.end_col_offset
    def seg(s, n): return s.raw[slice(*s.pos(n))].decode()
def faults(s):
    out = []; seg = s.seg
    def top(body, cls=None):
        for n in body:
            if isinstance(n, ast.ClassDef): yield from top(n.body, n.name)
            else: yield n, cls
    for unit, cls in top(s.tree.body):
        def add(what, n, new, at=None):
            if n.lineno in s.want: out.append(dict(file=s.name, line=n.lineno, last=n.end_lineno, pr=s.want[n.lineno], what=what[:150], a=(at or s.pos(n))[0], b=(at or s.pos(n))[1], new=new, unit=getattr(unit, "name", None), cls=cls, ul=(min([unit.lineno, *[d.lineno for d in getattr(unit, "decorator_list", [])]]), unit.end_lineno), fn=isinstance(unit, (ast.FunctionDef, ast.AsyncFunctionDef))))
        fn = isinstance(unit, (ast.FunctionDef, ast.AsyncFunctionDef))
        if not any(l in s.want for l in range(unit.lineno, unit.end_lineno + 1)): continue
        for n in ast.walk(unit):
            if isinstance(n, (ast.If, ast.IfExp, ast.While)): add(f"not {seg(n.test)}", n.test, f"(not ({seg(n.test)}))")
            elif isinstance(n, ast.comprehension):
                for t in n.ifs: add(f"for .. if not {seg(t)}", t, f"(not ({seg(t)}))")
            elif isinstance(n, ast.BoolOp):
                op = " and " if isinstance(n.op, ast.And) else " or "
                for i, v in enumerate(n.values):
                    if v.lineno in s.want: out.append(None); add(f"without{op}{seg(v)}", v, None); m = out.pop(); out.pop(); m["a"], m["b"] = s.pos(n); m["new"] = "(" + op.join(f"({seg(x)})" for j, x in enumerate(n.values) if j != i) + ")"; out.append(m)
            elif isinstance(n, ast.Constant) and type(n.value) in (int, float): add(f"{n.value} -> {n.value * 2 or 1}", n, repr(n.value * 2 or 1))
            elif isinstance(n, (ast.Continue, ast.Break)): add(f"no {seg(n)}", n, "pass")
            elif isinstance(n, ast.Compare) and len(n.ops) == 1 and type(n.ops[0]) in (ast.Lt, ast.LtE, ast.Gt, ast.GtE):
                o = {ast.Lt: "<=", ast.LtE: "<", ast.Gt: ">=", ast.GtE: ">"}[type(n.ops[0])]; add(f"{seg(n)} with {o}", n, f"({seg(n.left)} {o} {seg(n.comparators[0])})")
            elif isinstance(n, (ast.Expr, ast.AugAssign)) and fn and not (isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant)): add(f"no {seg(n)}", n, "None" if isinstance(n, ast.AugAssign) or not isinstance(n.value, (ast.Yield, ast.YieldFrom)) else "None")
            elif isinstance(n, ast.keyword) and n.arg and fn: 
                a, b = s.pos(n); e = s.raw[b:b + 200]; k = len(e) - len(e.lstrip()); b2 = b + k + 1 if e.lstrip()[:1] == b"," else b
                add(f"without {seg(n)}", n, "", (a, b2))
            elif isinstance(n, ast.Call) and seg(n.func) == "re.compile" and not fn: add("matches nothing", n.args[0], 'r"(?!)"')
    good = [m for m in out if m]; return good
def renew(s, m):
    """put the fault in: the code of one function, or one value of the module"""
    f, l = m["ul"]; a, b = s.at[f - 1], s.at[l]; text = (s.raw[a:m["a"]] + m["new"].encode() + s.raw[m["b"]:b]).decode(); d = s.mod.__dict__
    tree = ast.parse("if 1:\n" + text if text[:1] in " \t" else text); node = tree.body[0].body[0] if text[:1] in " \t" else tree.body[0]
    if not m["fn"]:
        if m["cls"] or not isinstance(node, ast.Assign): raise RuntimeError("skip: no plain value")
        names = [n.id for t in node.targets for n in ast.walk(t) if isinstance(n, ast.Name)]; old = {n: d[n] for n in names}; ns = dict(d); exec(compile(ast.Module([node], []), s.mod.__file__, "exec", FLAGS), ns)
        for n in names:
            for mod in list(sys.modules.values()):
                g = getattr(mod, "__dict__", None)
                if isinstance(g, dict) and g.get(n) is old[n] and (mod is s.mod or type(old[n]) not in (int, float, bool) or n.startswith("_")): g[n] = ns[n]
        return
    node.decorator_list = []; ast.increment_lineno(tree, f - 1 - (text[:1] in " \t")); ns = {}
    glob = dict(d); exec(compile(ast.Module([node], []), s.mod.__file__, "exec", FLAGS), glob, ns); new = ns[m["unit"]]
    old = vars(d[m["cls"]])[m["unit"]] if m["cls"] else d[m["unit"]]
    old = getattr(old, "fget", None) or getattr(old, "__func__", None) or old
    while hasattr(old, "__wrapped__"): old = old.__wrapped__
    if len(old.__code__.co_freevars) != len(new.__code__.co_freevars): raise RuntimeError("skip: closure")
    old.__code__ = new.__code__; old.__defaults__ = new.__defaults__; old.__kwdefaults__ = new.__kwdefaults__
def pytest_runtestloop(session):
    items = session.items; T0 = time.time(); srcs = {n: Src(n) for n in LINES}; files = {s.mod.__file__: n for n, s in srcs.items()}
    def base(part):
        M = sys.monitoring; M.use_tool_id(3, "mx"); seen = [set()]; want = {f: srcs[n].want for f, n in files.items()}
        def line(code, no):
            if code.co_filename in want: seen[0].add((code.co_filename, no))
            return M.DISABLE
        M.register_callback(3, M.events.LINE, line); M.set_events(3, M.events.LINE); res = []
        for it, then in zip(part, [*part[1:], None]):
            seen[0] = set(); M.restart_events(); bad, secs = run_item(it, 300, then); res.append([it.nodeid, bad, secs, sorted(f"{files[f]}:{n}" for f, n in seen[0])])
        return res
    k = max(1, JOBS); pool([(lambda p=items[i::k]: base(p), f"base_{i}") for i in range(k)], 1500)
    B = {}
    for i in range(k): B.update({r[0]: r[1:] for r in json.load(open(f"{OUT}/base_{i}.json"))})
    print("base", len(B), "tests, failed", [n for n, r in B.items() if r[0]], round(time.time() - T0), "s", flush=True)
    runs = collections.defaultdict(set)
    for n, r in B.items():
        for x in r[2]: runs[x].add(n)
    F = [m for s in srcs.values() for m in faults(s)][::STEP]; print("faults", len(F), collections.Counter(m["pr"] for m in F), flush=True)
    names = [it.nodeid for it in items]; index = {n: i for i, n in enumerate(names)}
    def trial(m):
        s = srcs[m["file"]]; renew(s, m)
        if m["fn"]:
            # the statement may be noted under another of its lines
            near = set()
            for l in range(m["line"] - 0, m["last"] + 1): near |= runs.get(f"{m['file']}:{l}", set())
            l = m["line"]
            while not near and l >= m["ul"][0]: l -= 1; near = runs.get(f"{m['file']}:{l}", set())
        else: near = {n for n, r in B.items() if any(x.startswith(m["file"] + ":") for x in r[2])}
        bad = []; ran = 0
        todo = [it for it in items if it.nodeid in near and not B[it.nodeid][0]]
        for it, then in zip(todo, [*todo[1:], None]):
            ran += 1; b, _ = run_item(it, max(20, 8 * B[it.nodeid][1]), then)
            if b: bad.append(index[it.nodeid])
        return dict(ran=ran, bad=bad)
    jobs = [(lambda m=m: trial(m), f"m_{i}") for i, m in enumerate(F)]
    clean = [(lambda: dict(bad=[index[it.nodeid] for it, then in zip(items, [*items[1:], None]) if run_item(it, 300, then)[0]]), f"clean_{i}") for i in range(3)]
    pool(clean + jobs, 1500); res = []
    for i, m in enumerate(F):
        p = f"{OUT}/m_{i}"; r = json.load(open(p + ".json")) if os.path.exists(p + ".json") else dict(err=open(p + ".err").read()[-300:] if os.path.exists(p + ".err") else "gone")
        res.append({**{k: m[k] for k in ("file", "line", "pr", "what")}, **r})
    json.dump(dict(names=names, secs=[B[n][1] for n in names], runs={n: B[n][2] for n in names}, faults=res, clean=[json.load(open(f"{OUT}/clean_{i}.json")) if os.path.exists(f"{OUT}/clean_{i}.json") else None for i in range(3)]), open(f"{OUT}/matrix.json", "w"))
    print("RESULT faults", len(F), "caught", sum(bool(r.get("bad")) for r in res), "missed", sum(r.get("bad") == [] for r in res), "no run", sum("err" in r for r in res), round(time.time() - T0), "s", flush=True); return True
