"""Hold host RAM so MemAvailable sits near a target, as on the reporter's 32 GB-visible machine.

Usage: ballast.py <target_available_gib> <ready_file>
Allocates in 1 GiB blocks of written (resident, committed) memory until available RAM reaches the
target, writes a READY JSON to <ready_file>, then sleeps until killed.
"""

import ctypes
import json
import os
import sys
import time

import numpy as np
import psutil

target_mib = float(sys.argv[1]) * 1024
ready = sys.argv[2]
blocks = []
locked = 0
libc = None
if sys.platform.startswith("linux"):
    try:
        libc = ctypes.CDLL("libc.so.6", use_errno = True)
    except OSError:
        libc = None
start = psutil.virtual_memory().available >> 20
# Swap can absorb blocks without moving available RAM; never hold more than the gap asks for.
max_blocks = max(0, int((start - target_mib) // 1024) + 2)
while (psutil.virtual_memory().available >> 20) > target_mib + 1024 and len(blocks) < max_blocks:
    a = np.ones(1 << 30, dtype = np.uint8)
    if libc is not None:
        if libc.mlock(ctypes.c_void_p(a.ctypes.data), ctypes.c_size_t(a.nbytes)) == 0:
            locked += 1
    blocks.append(a)
vm = psutil.virtual_memory()
info = {
    "status": "READY",
    "held_gib": len(blocks),
    "mlocked_gib": locked,
    "available_before_mib": start,
    "available_after_mib": vm.available >> 20,
    "total_mib": vm.total >> 20,
    "pid": os.getpid(),
}
with open(ready, "w", encoding = "utf-8") as f:
    json.dump(info, f)
print(json.dumps(info), flush = True)
while True:
    time.sleep(5)
    s = sum(int(x[:: 1 << 20].sum() > 0) for x in blocks)  # keep the pages touched
