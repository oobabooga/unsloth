import json, sys
for p in sys.argv[1:]:
    print("##", p)
    for r in map(json.loads, open(p)):
        print(f"{r['quant']:8s} avail {r['avail_gib']:2d} GiB  MATERIALIZE={r['materialize']!s:4s} moe-cache={r['moe_cache']} cache-ram={r['cache_ram']} load-mode={r['load_mode']} peak={r['peak_gib']} fits={r['fits_calls']}")
