import glob, json
for d in "FIL":
    for f in sorted(glob.glob(f'outputs/hcL/com_{d}/**/*.rec.json', recursive=True)):
        r = json.load(open(f))
        if r.get('arm') not in ('studio_main', 'mimir', 'mimir_fix') or r.get('task','').startswith('probe'): continue
        B = r['blobs']; q = r['reqs']; g = lambda x: sum((y.get('timings') or {}).get(x) or 0 for y in q); main = [x for x in q if B[x['tools']]]
        gaps = sorted(((main[i+1]['t'] - (main[i]['end'] or main[i]['t']), list(main[i]['calls'].values())[:1]) for i in range(len(main)-1)), key=lambda z: -z[0])[:2]
        drops = 0; prev = None
        for x in main:
            h = [y for y in x['msgs'] if B[y]['role'] != 'system']
            if prev and sum(y not in h for y in prev) >= 2: drops += 1
            prev = h
        th = sum(len(x['think']) for x in q)
        print(r['task'], r['arm'], 'R' if r['score']['right'] else '-', f"{r['secs']:.0f}s main {len(main)} side {len(q)-len(main)} read {g('prompt_n')} cached {g('cache_n')} wrote {g('predicted_n')} read_s {g('prompt_ms')/1000:.0f} write_s {g('predicted_ms')/1000:.0f} top {max((y.get('timings') or {}).get('prompt_n',0)+(y.get('timings') or {}).get('cache_n',0) for y in q)} drops {drops} cut {sum(x['finish']=='length' for x in main)}", 'gaps', [(round(a), str(c)[:110]) for a, c in gaps])
