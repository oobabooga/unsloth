"""anon_sampler.py --out F [--interval S]: peak RssAnon / VmRSS summed per UNSLOTH_STUDIO_HOME process group (every
process whose environment names a Studio home), plus system AnonPages, sampled until SIGTERM / --stop-file. Writes
JSON every 5 s and on exit (Linux only; observe-only)."""
import argparse
import json
import os
import signal
import time

ap = argparse.ArgumentParser()
ap.add_argument("--out", required = True)
ap.add_argument("--interval", type = float, default = 0.25)
ap.add_argument("--stop-file")
a = ap.parse_args()
homes, homecache, sysmax = {}, {}, {"anon_kib": 0, "t": None}
stop = [False]
signal.signal(signal.SIGTERM, lambda *x: stop.__setitem__(0, True))


def home_of(pid):
    if pid in homecache:
        return homecache[pid]
    h = None
    try:
        with open(f"/proc/{pid}/environ", "rb") as f:
            for kv in f.read().split(b"\0"):
                if kv.startswith(b"UNSLOTH_STUDIO_HOME="):
                    h = kv.split(b"=", 1)[1].decode(errors = "replace")
                    break
    except OSError:
        return None
    homecache[pid] = h
    return h


def status(pid):
    out = {}
    try:
        with open(f"/proc/{pid}/status") as f:
            for line in f:
                if line.startswith(("RssAnon:", "VmRSS:", "RssFile:", "RssShmem:")):
                    k, v = line.split(":", 1)
                    out[k] = int(v.split()[0])
    except OSError:
        pass
    return out


def dump():
    tmp = a.out + ".tmp"
    with open(tmp, "w", encoding = "utf-8") as f:
        json.dump({"homes": homes, "system_anon_peak": sysmax, "interval_s": a.interval}, f, indent = 1)
    os.replace(tmp, a.out)


last = 0.0
while not stop[0] and not (a.stop_file and os.path.exists(a.stop_file)):
    now = time.time()
    live = set()
    agg = {}
    for d in os.listdir("/proc"):
        if not d.isdigit():
            continue
        pid = int(d)
        live.add(pid)
        h = home_of(pid)
        if not h:
            continue
        s = status(pid)
        g = agg.setdefault(h, {"anon": 0, "rss": 0, "n": 0})
        g["anon"] += s.get("RssAnon", 0)
        g["rss"] += s.get("VmRSS", 0)
        g["n"] += 1
    for pid in list(homecache):
        if pid not in live:
            homecache.pop(pid)
    for h, g in agg.items():
        r = homes.setdefault(h, {"first_t": now, "peak_anon_kib": 0, "peak_rss_kib": 0, "peak_anon_t": None,
                                 "max_procs": 0})
        r["last_t"] = now
        r["max_procs"] = max(r["max_procs"], g["n"])
        if g["anon"] > r["peak_anon_kib"]:
            r["peak_anon_kib"], r["peak_anon_t"] = g["anon"], now
        r["peak_rss_kib"] = max(r["peak_rss_kib"], g["rss"])
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("AnonPages:"):
                    v = int(line.split()[1])
                    if v > sysmax["anon_kib"]:
                        sysmax.update(anon_kib = v, t = now)
    except OSError:
        pass
    if now - last > 5:
        dump()
        last = now
    time.sleep(a.interval)
dump()
