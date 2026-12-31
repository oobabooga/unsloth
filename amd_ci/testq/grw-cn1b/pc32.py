# pc32.py : a PC with 32 GB (31 GiB usable) and 3 GB used by its desktop, as every part of unsloth reads it
import os
if os.environ.get("PC32") == "1":
    from unsloth_zoo import memory_budget as M; real = M.host_memory_bytes
    def host_memory_bytes():
        total, free = real(); return 31 << 30, max(0, (28 << 30) - (total - free))
    M.host_memory_bytes = host_memory_bytes
    print("PC32", [round(x / 2**30, 1) for x in host_memory_bytes()], flush = True)
