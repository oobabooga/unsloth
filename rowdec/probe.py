"""Order of the memory states for the card bench, every state read just before it. usage: probe.py WORKDIR"""
import glob, os, subprocess as sp, sys, time
H = os.path.dirname(os.path.abspath(__file__)); W = sys.argv[1]; J = os.path.join(W, "junk"); t0 = time.time()
def run(*a, to=900):
    print(f"[{time.time()-t0:.0f}s] {a[0]} {' '.join(map(str, a[1:]))[:120]}", flush=True)
    try: return sp.run([sys.executable, "-u", os.path.join(H, a[0]), *map(str, a[1:])], timeout=to).returncode
    except sp.TimeoutExpired: print("TIMEOUT", flush=True)
def bench(l, *x): run("coldmem.py", "state"); run("cardbench.py", l, *x)
bench("as_found"); run("coldmem.py", "purge"); bench("empty1")
run("coldmem.py", "fill", J, 112); bench("full1"); run("coldmem.py", "fill", J, 112)
m = "map=" + ",".join(sorted(glob.glob(J + "/*.bin"))[:4]); bench("full_map", m)
run("coldmem.py", "fill", J, 112); run("coldmem.py", "balloon", 40); bench("balloon40")
run("coldmem.py", "purge"); bench("empty2"); run("coldmem.py", "fill", J, 112); bench("full2"); run("cardbench.py", "full2_again"); run("coldmem.py", "purge"); bench("empty_map", m); bench("end")
