# usage: ballast.py GiB readyfile   holds GiB of touched anonymous host memory until killed
import sys, time, mmap
gib = float(sys.argv[1]); n = int(gib * (1 << 30))
bufs = []
chunk = 1 << 30
while n > 0:
    m = mmap.mmap(-1, min(chunk, n))
    for off in range(0, len(m), 4096):
        m[off] = 1
    bufs.append(m); n -= len(m)
open(sys.argv[2], "w").write(f"{gib}\n")
while True:
    time.sleep(3600)
