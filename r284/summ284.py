#!/usr/bin/env python3
"""Row 284 summary: medians per arm, A/A band, gains, exactness. usage: summ284.py OUT_DIR"""
import glob, json, os, re, statistics, sys
root = sys.argv[1]
for bdir in sorted(glob.glob(os.path.join(root, '*'))):
    if not os.path.isdir(bdir):
        continue
    build = os.path.basename(bdir)
    vals = {}
    for f in glob.glob(os.path.join(bdir, 'b_*_r*.jsonl')):
        m = re.match(r'b_(.+)_(R|A|B|C|R_aa|B_aa)_r(\d+)\.jsonl$', os.path.basename(f))
        if not m:
            continue
        name, arm, _ = m.groups()
        for line in open(f):
            j = json.loads(line)
            key = 'pp%d' % j['n_prompt'] if j['n_gen'] == 0 else 'tg%d' % j['n_gen']
            vals.setdefault((name, key), {}).setdefault(arm, []).append(j['avg_ts'])
    names = sorted({k[0] for k in vals})
    for name in names:
        shaf = os.path.join(bdir, 'kld_%s_sha.txt' % name)
        shas = dict(l.split() for l in open(shaf)) if os.path.exists(shaf) else {}
        evald = all(any('Final estimate' in l for l in open(os.path.join(bdir, 'kld_%s_%s.log' % (name, a)))) for a in ('R', 'A', 'B', 'C') if os.path.exists(os.path.join(bdir, 'kld_%s_%s.log' % (name, a))))
        exact = evald and len(shas) >= 3 and len(set(shas.values())) == 1
        eng = {a: sum(1 for l in open(p) if 'Q4K_EXACT=1 engaged' in l) for a in ('R', 'A', 'B', 'C')
               for p in [os.path.join(bdir, 'eng_%s_%s.log' % (name, a))] if os.path.exists(p)}
        print('== %s build=%s exact(all arms kld base sha equal)=%s %s engagement %s' % (
            name, build, exact, {k: v[:12] for k, v in shas.items()}, eng))
        print('| test | R | A | B | C | R_aa | B_aa | band% | A/R% | B/A% | B/R% | C/R% | n |')
        promote = False
        for key in sorted({k[1] for k in vals if k[0] == name}, key=lambda s: (s[:2], int(s[2:]))):
            d = vals[(name, key)]
            med = {a: statistics.median(v) for a, v in d.items()}
            band = max([abs(med[x] / med[y] - 1) * 100 for x, y in (('R_aa', 'R'), ('B_aa', 'B')) if x in med and y in med] or [float('nan')])
            g = lambda x, y: (med[x] / med[y] - 1) * 100 if x in med and y in med else float('nan')
            ba, br = g('B', 'A'), g('B', 'R')
            print('| %s | %s | %.2f | %+.2f | %+.2f | %+.2f | %+.2f | %d |' % (key, ' | '.join('%.2f' % med[a] if a in med else '-' for a in ('R', 'A', 'B', 'C', 'R_aa', 'B_aa')),
                  band, g('A', 'R'), ba, br, g('C', 'R'), min(len(v) for v in d.values())))
            if key.startswith('pp'):
                ref = ba if abs(g('A', 'R')) > band else max(ba, br)  # A inert (within band): compare B to stock too
                if ref - band >= 3.0:
                    promote = True
        print('verdict %s %s: %s\n' % (name, build, 'PROMOTE' if (exact and promote) else ('NOT EXACT' if not exact else 'HOLD (gain < 3% beyond band)')))
