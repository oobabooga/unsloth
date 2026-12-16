import glob, json, os, statistics, sys

cmd = sys.argv[1]
if cmd == "bench1":  # print one llama-bench jsonl file
    for l in open(sys.argv[2]):
        r = json.loads(l)
        print(f"  pp{r['n_prompt']} tg{r['n_gen']}: {r['avg_ts']:.2f} t/s {r['samples_ts']}")
elif cmd == "prompt":  # ~600-token deterministic prompt
    parts = [f"Entry {i}: station {i % 13} logged {i * 37 % 1000} readings of sensor {i * 11 % 97} at hour {i % 24}, "
             f"status {'ok' if i % 5 else 'check'}." for i in range(1, 31)]
    open(sys.argv[2], "w").write("Read the maintenance log below and write a short report of which stations need "
                                 "attention and why.\n" + " ".join(parts) + "\nReport:")
elif cmd == "summary":  # median of every rep per arm, both passes pooled
    L, s = sys.argv[2], {}
    for f in sorted(glob.glob(f"{L}/bench-*.jsonl")):
        arm = os.path.basename(f).split("-")[2].split(".")[0]
        for l in open(f):
            try:
                r = json.loads(l)
            except Exception:
                continue
            k = f"pp{r['n_prompt']}" if r["n_prompt"] else f"tg{r['n_gen']}"
            s.setdefault((arm, k), []).extend(r["samples_ts"])
    print("| test | base median t/s | head median t/s | change |")
    print("|---|---|---|---|")
    for k in ("pp512", "pp2048", "tg128"):
        b, h = s.get(("base", k)), s.get(("head", k))
        if not b or not h:
            print(f"| {k} | {b and statistics.median(b)} | {h and statistics.median(h)} | n/a |")
            continue
        mb, mh = statistics.median(b), statistics.median(h)
        print(f"| {k} | {mb:.2f} (n={len(b)}) | {mh:.2f} (n={len(h)}) | {100 * (mh / mb - 1):+.1f}% |")
