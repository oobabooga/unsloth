# judge.py ops|model OUT: time per op (or per token) of fix against base, first round dropped; negative = fix faster
import collections, json, statistics as st, sys
mode, out = sys.argv[1:3]; d = collections.defaultdict(dict)
if mode == 'ops':
    for l in open(out + '/perf.sql'):
        a, r, x = l.rstrip('\n').split('|', 2); f = x.split(' VALUES (', 1)[1].strip("');").split("', '")
        if float(f[9]) > 0: d[f[3] + ' ' + f[4]][a, int(r)] = float(f[9])
else:
    for l in open(out + '/bench.jsonl'):
        x = json.loads(l); d['pp%d' % x['n_prompt'] if x['n_prompt'] else 'tg%d' % x['n_gen']][x['arm'], x['round']] = 1e6 / x['avg_ts']
bad = 0
for k, v in d.items():
    m = {a: [t for (b, r), t in sorted(v.items()) if b == a and r > 0] for a in ('base', 'base_aa', 'fix')}
    if not all(m.values()): print('VOID', k); bad += 1; continue
    b = st.median(m['base'] + m['base_aa']); fx = 100*(st.median(m['fix'])/b - 1); aa = 100*(st.median(m['base_aa'])/st.median(m['base']) - 1)
    q = lambda x: st.quantiles(x, n=4); s = q(m['base'] + m['base_aa']); iqr = 100*(s[2] - s[0])/b
    v1 = 'PASS' if fx <= 1 else 'PASS (inside A/A)' if fx <= abs(aa) else 'FAIL'; bad += v1 == 'FAIL'
    print(f'{v1:5} fix {fx:+.2f}%  A/A {aa:+.2f}%  base IQR {iqr:.2f}%  n {len(m["fix"])}  base {b:.2f} us  {k[:150]}')
print('VERDICT', 'FAIL' if bad or not d else 'PASS', 'cases', len(d), 'bad', bad)
