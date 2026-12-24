"""Windows checks of windows_free_pages.py: does a mapped file keep its pages when dropped, and how fast does the step stop. usage: probe3.py WORKDIR"""
import importlib.util, json, mmap, os, subprocess as sp, sys, time
H = os.path.dirname(os.path.abspath(__file__)); J = os.path.join(sys.argv[1], "junk"); G = 6
if len(sys.argv) > 2:  # holder: map FILE, read every page, wait
    f = open(sys.argv[3], "rb"); m = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    if sys.argv[2] == "maponly": f.close()
    if sys.argv[2] == "handle": m.close(); [None for _ in iter(lambda: f.read(1 << 24), b"")]
    else: s = sum(m[i] for i in range(0, len(m), 4096))
    print("ready", flush=True); sys.stdin.readline(); sys.exit()
spec = importlib.util.spec_from_file_location("w", os.path.join(H, "windows_free_pages.py")); w = importlib.util.module_from_spec(spec); spec.loader.exec_module(w)
os.makedirs(J, exist_ok=True); p = os.path.join(J, "weights.bin"); b = os.urandom(1 << 24)
def out(**k): print("PROBE3 " + json.dumps(k), flush=True)
def fill():
    with open(p, "wb") as f:
        for _ in range(G * 64): f.write(b)
    with open(p, "rb") as f:
        while f.read(1 << 24): pass
def read():
    t = time.perf_counter()
    with open(p, "rb") as f:
        while f.read(1 << 24): pass
    return round(G * 1.0737 / (time.perf_counter() - t), 1)
out(free=w.free_pages_mib(), status=w._memory_status_mib())
sp.run([sys.executable, os.path.join(H, "coldmem.py"), "purge"]); out(after_purge=w.free_pages_mib())
for mode in ("mapped", "maponly", "handle", "none"):
    fill(); c = None
    if mode != "none":
        c = sp.Popen([sys.executable, __file__, sys.argv[1], mode, p], stdin=sp.PIPE, stdout=sp.PIPE, text=True); c.stdout.readline()
    a = w.free_pages_mib(); ok = w.drop_from_file_cache(p); time.sleep(0.5); z = w.free_pages_mib()
    out(mode=mode, opened=ok, freed_mib=z - a, read_after_gb_s=read())
    if c: c.stdin.write("\n"); c.stdin.flush(); c.wait()
for mib in (8192, 32768):
    t = time.perf_counter(); n = w._take_and_give_back(mib); out(take=mib, taken=n, seconds=round(time.perf_counter() - t, 2))
for after in (0.5, 2.0, 4.0):
    t = time.perf_counter(); hit = []
    def stopped():
        now = time.perf_counter() - t
        if now >= after: hit.append(now); return True
        return False
    n = w._take_and_give_back(49152, stopped); e = time.perf_counter() - t; out(stop_after=after, taken=n, seconds=round(e, 2), from_stop=round(e - after, 2), seen=[round(x, 2) for x in hit])
try: w.make_room_for_load(1000, "cpu", ()); out(cpu_target="ok")
except Exception as x: out(error=repr(x))
os.remove(p)
