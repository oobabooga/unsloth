"""Hold N GiB of touched private memory until killed, so the host reports less available RAM."""
import ctypes
import sys
import time

gib = float(sys.argv[1])
chunks = []
left = int(gib * 1024**3)
while left > 0:
    n = min(left, 1024**3)
    buf = bytearray(n)
    ctypes.memset((ctypes.c_char * n).from_buffer(buf), 1, n)
    chunks.append(buf)
    left -= n
print(f"hog ready: {gib:.1f} GiB", flush = True)
while True:
    time.sleep(3600)
