# Memory breakdown of Studio's backend. Started by cyc.py --probe through launch() below; answers ZZ_PROBE/NAME.go with ZZ_PROBE/NAME.txt.
import os, sys, threading, time
D = os.environ.get("ZZ_PROBE")
def rss():
    import psutil; m = psutil.Process().memory_info(); v = psutil.virtual_memory(); return f"rss {m.rss>>20} private {(getattr(m,'private',0) or 0)>>20} free {v.available>>20}"
def heaps():
    import ctypes
    if os.name != "nt":
        c = ctypes.CDLL("libc.so.6")
        class I(ctypes.Structure): _fields_ = [(x, ctypes.c_size_t) for x in "arena ordblks smblks hblks hblkhd usmblks fsmblks uordblks fordblks keepcost".split()]
        c.mallinfo2.restype = I; i = c.mallinfo2(); return f"glibc arena {i.arena>>20} mmapped {i.hblkhd>>20} used {i.uordblks>>20} free {i.fordblks>>20}"
    k = ctypes.windll.kernel32
    class S(ctypes.Structure): _fields_ = [("cb", ctypes.c_ulong), ("a", ctypes.c_size_t), ("c", ctypes.c_size_t), ("r", ctypes.c_size_t), ("m", ctypes.c_size_t)]
    n = k.GetProcessHeaps(0, None); hs = (ctypes.c_void_p * n)(); k.GetProcessHeaps(n, hs); o = []
    k.HeapSummary.argtypes = [ctypes.c_void_p, ctypes.c_ulong, ctypes.c_void_p]
    for h in hs:
        s = S(); s.cb = ctypes.sizeof(s)
        if k.HeapSummary(h, 0, ctypes.byref(s)): o.append((s.c >> 20, s.a >> 20))
    return "win heaps (committed, used): " + str(sorted(o, reverse = True)[:6])
def regions():
    if os.name != "nt":
        rows = []; cur = None
        for l in open("/proc/self/smaps"):
            h = l.split(" ")[0]
            if "-" in h and ":" not in h: cur = l.split(maxsplit = 5); cur = cur[5].strip() if len(cur) > 5 else "anon"
            elif l.startswith("Rss:"): rows.append((int(l.split()[1]) >> 10, cur))
        t = {}
        for m, n in rows: t[n] = t.get(n, 0) + m
        return "\n".join(f"   {m} MiB {n}" for n, m in sorted(t.items(), key = lambda x: -x[1])[:14]) + "\n   biggest anon: " + str(sorted((r[0] for r in rows if r[1] == "anon"), reverse = True)[:20])
    import ctypes; k = ctypes.windll.kernel32
    class B(ctypes.Structure): _fields_ = [("base", ctypes.c_ulonglong), ("alloc", ctypes.c_ulonglong), ("ap", ctypes.c_ulong), ("part", ctypes.c_ulong), ("size", ctypes.c_ulonglong), ("state", ctypes.c_ulong), ("prot", ctypes.c_ulong), ("type", ctypes.c_ulong), ("x", ctypes.c_ulong)]
    k.VirtualQuery.argtypes = [ctypes.c_ulonglong, ctypes.c_void_p, ctypes.c_size_t]; k.VirtualQuery.restype = ctypes.c_size_t
    a = 0; b = B(); al = {}; tot = {}
    while a < 1 << 47 and k.VirtualQuery(a, ctypes.byref(b), ctypes.sizeof(b)):
        if b.state == 0x1000:
            kind = {0x20000: "private", 0x40000: "mapped", 0x1000000: "image"}.get(b.type, "?") + f" prot {b.ap:#x}"; tot[kind] = tot.get(kind, 0) + b.size; al[(b.alloc, kind)] = al.get((b.alloc, kind), 0) + b.size
        a = b.base + max(b.size, 4096)
    h = {}
    for (_, kind), s in al.items():
        q = next(n for n in (1, 4, 16, 64, 256, 1024, 1 << 30) if s >> 20 < n); z = h.setdefault((kind, q), [0, 0]); z[0] += 1; z[1] += s
    return "\n".join(f"   {v>>20} MiB {n}" for n, v in sorted(tot.items(), key = lambda x: -x[1])[:8]) + "\n   by size of allocation (kind, below MiB): count, MiB " + str([(k_, v[0], v[1] >> 20) for k_, v in sorted(h.items(), key = lambda x: -x[1][1])[:14]]) + "\n   biggest " + str([(s >> 20, k_[1]) for k_, s in sorted(al.items(), key = lambda x: -x[1])[:16]])
def probe(f):
    import ctypes, gc, torch
    p = lambda *a: print(*a, file = f, flush = True)
    p("AT START", rss()); p(heaps()); G = torch.cuda.is_available(); p("torch", torch.__version__) if not G else p("torch", torch.__version__, "alloc", torch.cuda.memory_allocated() >> 20, "reserved", torch.cuda.memory_reserved() >> 20, "mem_get_info", [x >> 20 for x in torch.cuda.mem_get_info()])
    try: s = torch.cuda.host_memory_stats(); p("host pinned", {k: v >> 20 for k, v in s.items() if "bytes" in k and v and "current" in k})
    except Exception as e: p("host pinned", repr(e))
    ten = {}
    for o in gc.get_objects():
        try:
            if isinstance(o, torch.Tensor): st = o.untyped_storage(); ten[st.data_ptr()] = (st.nbytes(), str(o.device), str(tuple(o.shape)), str(o.dtype))
        except Exception: pass
    by = {}
    for n, d, *_ in ten.values(): by[d] = by.get(d, 0) + n
    p("live tensors", len(ten), {k: v >> 20 for k, v in by.items()}, "biggest", [(n >> 20, *r) for n, *r in sorted(ten.values(), reverse = True)[:8]]); p(regions())
    n = gc.collect(); p("AFTER gc.collect", n, rss()); torch.cuda.empty_cache(); p("AFTER empty_cache", rss(), "reserved", torch.cuda.memory_reserved() >> 20 if G else "-")
    for name, fn in (("host empty", lambda: torch._C._host_emptyCache()), ("ipc_collect", torch.cuda.ipc_collect), ("compiler.reset", lambda: (torch.compiler.reset(), gc.collect()))):
        try: fn(); p("AFTER", name, rss())
        except Exception as e: p(name, repr(e))
    if os.name == "nt":
        for lib in ("ucrtbase", "msvcrt"): getattr(ctypes.CDLL(lib), "_heapmin")(); p("AFTER _heapmin", lib, rss())
        def ask():
            try: torch.empty(1 << 47, dtype = torch.uint8)
            except RuntimeError as e: return str(e).splitlines()[0][:120]
        t = time.time(); e = ask(); p("AFTER the impossible request (this thread)", rss(), f"{(time.time() - t) * 1000:.0f} ms", e)
        k = ctypes.windll.kernel32; k.HeapCompact.argtypes = [ctypes.c_void_p, ctypes.c_ulong]; m = k.GetProcessHeaps(0, None); hs = (ctypes.c_void_p * m)(); k.GetProcessHeaps(m, hs); [k.HeapCompact(h, 0) for h in hs]; p("AFTER HeapCompact", rss()); p(heaps()); ctypes.windll.psapi.EmptyWorkingSet(ctypes.c_void_p(k.GetCurrentProcess() or -1)); time.sleep(3); p("AFTER EmptyWorkingSet", rss())
    else: ctypes.CDLL("libc.so.6").malloc_trim(0); p("AFTER malloc_trim", rss()); p(heaps())
    p("PROBE END")
def loop():
    while True:
        time.sleep(0.5)
        for n in os.listdir(D):
            if n.endswith(".go"):
                try: os.rename(os.path.join(D, n), os.path.join(D, n + "ne"))
                except OSError: continue
                import traceback
                with open(os.path.join(D, n[:-3] + ".txt"), "w") as f:
                    try: probe(f)
                    except Exception: traceback.print_exc(file = f); print("PROBE END", file = f)
def launch():
    if D: threading.Thread(target = loop, daemon = True).start()
    import unsloth_cli
    print("STUDIO FROM", unsloth_cli.__file__, flush = True)
    app = unsloth_cli.app
    app()
