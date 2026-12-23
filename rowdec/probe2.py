"""Which cheap step brings the card's memory back to full speed after the file cache filled the RAM. usage: probe2.py WORKDIR"""
import glob, os, subprocess as sp, sys, time
H = os.path.dirname(os.path.abspath(__file__)); W = sys.argv[1]; J = os.path.join(W, "junk"); t0 = time.time()
def run(*a, to=900):
    print(f"[{time.time()-t0:.0f}s] {a[0]} {' '.join(map(str, a[1:]))[:120]}", flush=True)
    try: return sp.run([sys.executable, "-u", os.path.join(H, a[0]), *map(str, a[1:])], timeout=to).returncode
    except sp.TimeoutExpired: print("TIMEOUT", flush=True)
def bench(l, *x): run("coldmem.py", "state"); run("cardbench2.py", l, *x)
def full(): run("coldmem.py", "purge"); run("coldmem.py", "fill", J, 112)
full(); bench("full1")
full(); run("coldmem.py", "drop", os.path.join(J, "*.bin")); bench("drop_all")
full(); run("coldmem.py", "drop", os.path.join(J, "j0[0-3].bin")); bench("drop_28gb")
full(); run("coldmem.py", "touch", 28, 8); bench("touch28_t8")
full(); run("coldmem.py", "touch", 28, 16); bench("touch28_t16")
full(); run("coldmem.py", "touch", 12, 8); bench("touch12_of_24")
full(); bench("same_process_touch28", "pre=28")
full(); bench("full2")
run("coldmem.py", "purge"); bench("empty")
