#!/usr/bin/env python3
"""memsumm.py DIR: per mem_<arm>.log START segment -> peak VmHWM / VmRSS / RssAnon (GiB), min MemAvailable (GiB), majflt delta, seconds."""
import glob, os, sys
for f in sorted(glob.glob(os.path.join(sys.argv[1], "mem_*.log"))):
    segs = []; cur = None
    for l in open(f):
        p = l.split()
        if p[0] == "START":
            cur = []; segs.append(cur); continue
        if cur is None or len(p) < 9:
            continue
        try:
            cur.append([float(x) for x in p[:9]])
        except ValueError:
            pass
    for i, s in enumerate(segs):
        if not s:
            print(os.path.basename(f), i, "no samples"); continue
        g = lambda k, fn: fn(r[k] for r in s) / 1048576
        print("%s launch%d secs=%.0f hwm=%.2f rss_max=%.2f anon_max=%.2f file_max=%.2f memavail_min=%.2f majflt=%d" % (
            os.path.basename(f)[4:-4], i, s[-1][0] - s[0][0], g(2, max), g(3, max), g(4, max), g(5, max), g(1, min), s[-1][6] - s[0][6]))
