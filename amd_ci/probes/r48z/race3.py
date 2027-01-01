"""Packed 4 and 6 bit INT8 layers: the same kernel at every start, the quicker one, and what a start costs.
Arms: main and new with an empty folder at each start, main_used and new_used with a folder of their own that stays. Each start is a new Python.
usage: race3.py MAIN_BACKEND FIX_BACKEND WORKDIR [STARTS]"""
import json, os, statistics, subprocess, sys, threading, time
from pathlib import Path
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H))
SHAPES = [(4096, 4096), (3840, 3840), (2048, 2048), (16384, 4096)]; ROWS = [128, 1024, 4096]
ROUNDS = 9


def child(back):
    T0 = time.perf_counter(); sys.path.insert(0, back)
    import torch, core.inference.diffusion_grouped_int8 as g
    Event = lambda: torch.cuda.Event(enable_timing = True)
    def wall(run, n = 1):
        torch.cuda.synchronize(); t = time.perf_counter()
        for _ in range(n): run()
        torch.cuda.synchronize(); return (time.perf_counter() - t) * 1000 / n
    sq = torch.ones(2048, 2048, device = "cuda"); sq_out = torch.empty_like(sq); fill = [4]
    def card_ms(routes, x):
        """median ms of the card alone: every launch goes out while the card still works on something else"""
        got = {k: [] for k in routes}; n = 0
        while n < ROUNDS and fill[0] <= 4096:
            marks = [Event() for _ in range(len(routes) + 1)]
            for _ in range(fill[0]): torch.mm(sq, sq, out = sq_out)
            marks[0].record()
            for m, run in zip(marks[1:], routes.values()): run(x); m.record()
            late = marks[0].query(); marks[-1].synchronize()
            if late: fill[0] *= 2; continue
            for k, a, b in zip(routes, marks, marks[1:]): got[k].append(a.elapsed_time(b))
            n += 1
        return {k: round(statistics.median(v), 4) for k, v in got.items() if v}
    def idle_ms(routes, x):
        """median ms on a card that waits for each launch: how main's race times"""
        out = {}
        for k, run in routes.items():
            v = []
            for _ in range(ROUNDS): a, b = Event(), Event(); a.record(); run(x); b.record(); b.synchronize(); v.append(a.elapsed_time(b))
            out[k] = round(statistics.median(v), 4)
        return out
    def launch_ms(routes, x):
        out = {}
        for k, run in routes.items():
            v = []
            for _ in range(ROUNDS): torch.cuda.synchronize(); t = time.perf_counter(); run(x); v.append((time.perf_counter() - t) * 1000)
            out[k] = round(statistics.median(v), 4)
        torch.cuda.synchronize(); return out
    ready = time.perf_counter() - T0; setup = []; cases = []
    with torch.inference_mode():
        for fmt, bits in g.GROUPED_BITS.items():
            for o, i in SHAPES:
                torch.manual_seed(0); q = g.quantize_grouped(torch.randn(o, i, device = "cuda") * .02, fmt); torch.cuda.synchronize(); t = time.perf_counter()
                m = g.grouped_linear_class()(i, o, qdata = q[""], s_rel = q[".weight_s_rel"], s_channel = q[".weight_s_channel"], bits = bits, group_size = g.DEFAULT_GROUP, rotation = g.DEFAULT_ROTATION, compute_dtype = torch.bfloat16).cuda(); torch.cuda.synchronize()
                setup.append(round(time.perf_counter() - t, 3))
                for r in ROWS: cases.append((f"{bits}bit {o}x{i} rows {r}", m, torch.randn(1, r, i, device = "cuda", dtype = torch.bfloat16)))
        out = {}
        for name, m, x in cases:   # the first step: one call each, in which main and new race
            first = wall(lambda: m(x)) / 1000; out[name] = {"pick": m._route, "first_s": round(first, 3)}
        names = [c[0] for c in cases]; step2 = sum(wall(lambda: m(x)) for _, m, x in cases)
        for name, m, x in cases:   # afterwards, everything built: what is really quicker?
            routes = dict(m._routes(x)); [run(x) for run in routes.values()]
            out[name].update(card = card_ms(routes, x), idle = idle_ms(routes, x), launch = launch_ms(routes, x), loop = {k: round(wall(lambda: run(x), 12), 4) for k, run in routes.items()})
    try: import triton; tv = triton.__version__
    except Exception as ex: tv = repr(ex)[:80]
    from core.inference import diffusion_native_quant as nq
    m = cases[0][1]
    print("CARD", torch.__version__, "| triton", tv, "|", torch.cuda.get_device_name(0), "| tuned", m._tuned, "rotq", m._rotq, "fused", m._fused_ok, "| compiled linear", nq._FUSED_STATE["fn"] is not None, nq._FUSED_STATE["failed"], nq._FUSED_STATE["devices"], "| filler", fill[0], flush = True)
    print("START " + json.dumps({"ready_s": round(ready, 2), "setup_s": setup, "first_step_s": round(sum(out[n]["first_s"] for n in names), 3), "second_step_ms": round(step2, 2), "cases": out}), flush = True)


def readings(back):
    """(free card MiB, free RAM GB, shared GPU memory GB of one process tree)"""
    if os.name != "nt": return (lambda: 1 << 20), (lambda: 1 << 20), (lambda pid: 0)
    import watchdog as wd; sys.path.insert(0, back); from utils.hardware.hardware import _windows_gpu_memory_samples as samples
    return wd.nvml(), wd.ram_free_gb, lambda pid: wd.shared_gb(pid, samples)


def start(back, home, read):
    card, ram, shared = read
    if card() < 4096 or ram() < 12: print(f"GUARD no start: card {card()} MiB, RAM {ram():.1f} GB free", flush = True); return None
    p = subprocess.Popen([sys.executable, os.path.abspath(__file__), "child", back], env = {**os.environ, "UNSLOTH_STUDIO_HOME": str(home), "HF_HOME": str(home / "hf")}, stdout = subprocess.PIPE, stderr = subprocess.PIPE, text = True); why = []
    try: base = shared(p.pid)
    except Exception as ex: p.kill(); print(f"GUARD shared graphics memory cannot be read: {ex!r}"[:200], flush = True); return None
    def watch(name, every, check):
        bad = 0
        while p.poll() is None and not why:
            try: w = check(); bad = 0
            except Exception as ex: bad += 1; w = f"{name} cannot be read: {ex!r}"[:160] if bad >= 3 else None
            if w: why.append(w); p.kill()
            time.sleep(every)
    for a in (("card", .1, lambda: f"{card()} MiB of the card free" if card() < 1024 else None), ("RAM", .3, lambda: f"{ram():.1f} GB of RAM free" if ram() < 8 else None), ("shared", .3, lambda: "shared graphics memory grew by more than 512 MiB" if shared(p.pid) - base > .5 else None)): threading.Thread(target = watch, args = a, daemon = True).start()
    try: so, se = p.communicate(timeout = 240)
    except subprocess.TimeoutExpired: p.kill(); so, se = p.communicate(); why.append("240 s are over")
    if why: print("GUARD ended the process:", why[0], flush = True); return None
    got = [l for l in so.splitlines() if l.startswith("START ")]
    if not got: print(se[-1500:], flush = True); return None
    return json.loads(got[0][6:]), [l for l in so.splitlines() if l.startswith("CARD")]


def main():
    back = {"main": sys.argv[1], "main_used": sys.argv[1], "new": sys.argv[2], "new_used": sys.argv[2]}; W = Path(sys.argv[3]); N = int(sys.argv[4]) if len(sys.argv) > 4 else 8; read = readings(sys.argv[2]); runs = {a: [] for a in back}; T0 = time.time()
    for n in range(N):
        for arm in (list(back), list(back)[::-1])[n % 2]:
            home = W / (f"home_{arm}" if arm.endswith("used") else f"home_{arm}_{n}"); home.mkdir(parents = True, exist_ok = True); r = start(back[arm], home, read)
            if r is None: print("STOPPED", flush = True); print("DONE", {a: len(v) for a, v in runs.items()}, flush = True); return
            if not n: print(arm, *r[1], flush = True)
            print("RUN", n, arm, json.dumps(r[0]), flush = True); runs[arm].append(r[0])
    med = statistics.median; kind = lambda p: "dense" if p == "dense" else "int8"
    flips = {a: 0 for a in back}; slow = {a: [0, ""] for a in back}
    for key in runs["main"][0]["cases"]:
        every = [r["cases"][key] for rs in runs.values() for r in rs]; line = []
        ms = {how: {k: med(c[how][k] for c in every if k in c[how]) for k in every[0][how]} for how in ("card", "idle", "launch", "loop")}
        for arm, rs in runs.items():
            picks = [r["cases"][key]["pick"] for r in rs]; flips[arm] += len(set(map(kind, picks))) > 1
            worst = max(ms["card"].get(p, 0) for p in picks) / min(ms["card"].values()) - 1
            if worst > slow[arm][0]: slow[arm] = [worst, key]
            line.append(f"{arm} {'/'.join(f'{p} {picks.count(p)}' for p in sorted(set(picks)))}{' FLIPS' if len(set(map(kind, picks))) > 1 else ''}")
        spread = max((max(c["card"][k] for c in every) / min(c["card"][k] for c in every) - 1) for k in every[0]["card"])
        print("ROW", key, "|", " | ".join(line), "|", " | ".join(f"{how} {' '.join(f'{k} {v:.3f}' for k, v in d.items())}" for how, d in ms.items()), f"| card spread {spread:.0%}", flush = True)
    for arm, rs in runs.items():
        later = rs[1:] or rs
        print("SUM", arm, "| cases that flip", flips[arm], "of", len(rs[0]["cases"]), f"| slowest pick on a busy card {slow[arm][0]:+.1%} {slow[arm][1]} | layers made, s", med(round(sum(r["setup_s"]), 2) for r in later), "| first step, s", med(r["first_step_s"] for r in later), "| both, s", [round(sum(r["setup_s"]) + r["first_step_s"], 2) for r in rs], "| second step, ms", med(r["second_step_ms"] for r in later), flush = True)
    print("DONE", {a: len(v) for a, v in runs.items()}, f"{(time.time() - T0) / 60:.1f} min", flush = True)


if sys.argv[1] == "child": child(sys.argv[2])
else: main()
