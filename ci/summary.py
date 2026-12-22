# summary.py <outdir>: rows table from results.jsonl + peak unified memory per row label + sd-server latent-frame lines.
import csv, json, os, re, sys
O = sys.argv[1]
rows = [json.loads(l) for l in open(f"{O}/results.jsonl")] if os.path.exists(f"{O}/results.jsonl") else []
mem, base = {}, None
if os.path.exists(f"{O}/mem.csv"):
    for r in csv.DictReader(open(f"{O}/mem.csv")):
        key = r["label"].split(":")[0]
        gpu = int(r["gtt_used_mib"]) + int(r["vram_used_mib"])
        m = mem.setdefault(key, dict(gpu_mib=0, min_avail_mib=10**9, sd_rss_mib=0, studio_rss_mib=0))
        m["gpu_mib"] = max(m["gpu_mib"], gpu); m["min_avail_mib"] = min(m["min_avail_mib"], int(r["memavail_mib"]))
        m["sd_rss_mib"] = max(m["sd_rss_mib"], int(r["rss_sd_mib"])); m["studio_rss_mib"] = max(m["studio_rss_mib"], int(r["rss_studio_mib"]))
        if r["label"] == "idle" and base is None:
            base = dict(gpu_mib=gpu, avail_mib=int(r["memavail_mib"]))
print("## Cosmos3 rows (gfx1151, 832x480, 53 frames T2V / 33-frame restyle)\n")
print(f"Idle baseline: {base}. Peak unified = GTT+VRAM used (both system RAM on this APU); min MemAvailable shows whole-system pressure.\n")
for r in rows:
    print("- " + json.dumps({k: v for k, v in r.items() if k != "t"}, default=str)[:3500])
print("\n## Peak memory by row\n")
for k, v in sorted(mem.items()):
    print(f"- {k}: {v}")
log = f"{O}/studio-server.log"
if os.path.exists(log):
    lat = [l.rstrip() for l in open(log, errors="replace") if "cosmos3: latent frame" in l or "cosmos3: " in l and "latent frames in" in l]
    if lat:
        print("\n## sd-server cosmos3 latent-frame lines (verbatim)\n")
        for l in lat[:80]:
            print("    " + l[:300])
