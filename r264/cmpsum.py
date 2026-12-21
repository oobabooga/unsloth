import sys, re, statistics as st
pat = re.compile(r'FA_CMP (\d+): (\S+) n_kv (\d+) n_q (\d+) n_kv_max (\d+) rows (\d+) \| relL2 A (\S+)/(\S+) D (\S+)/(\S+) AD (\S+)/(\S+) \(mean/max\) \| maxabs A (\S+) D (\S+) \| A>10xD (\d+) nonfinite (\d+)')
rows = []
for l in open(sys.argv[1], errors='replace'):
    m = pat.search(l)
    if m:
        g = m.groups()
        rows.append(dict(name=g[1], n_kv=int(g[2]), n_q=int(g[3]), Am=float(g[6]), Ax=float(g[7]), Dm=float(g[8]), Dx=float(g[9]),
                         ADm=float(g[10]), ADx=float(g[11]), aA=float(g[12]), aD=float(g[13]), w10=int(g[14]), nf=int(g[15])))
if not rows:
    print('CMPSUM no FA_CMP lines'); sys.exit(0)
def q(v, p): v = sorted(v); return v[min(len(v)-1, int(p*len(v)))]
A = [r['Am'] for r in rows]; D = [r['Dm'] for r in rows]; AD = [r['ADm'] for r in rows]
Ax = [r['Ax'] for r in rows]; Dx = [r['Dx'] for r in rows]
ratio = [r['Am']/max(r['Dm'], 1e-12) for r in rows]
print('CMPSUM calls %d n_q %s n_kv %d..%d nonfinite %d | mean relL2 vs f32 ref: A(normal) %.3e  D(stock dense) %.3e  A-D %.3e' % (
    len(rows), sorted(set(r['n_q'] for r in rows)), min(r['n_kv'] for r in rows), max(r['n_kv'] for r in rows), sum(r['nf'] for r in rows),
    st.mean(A), st.mean(D), st.mean(AD)))
print('CMPSUM per-call mean relL2 p50/p99/max: A %.3e/%.3e/%.3e  D %.3e/%.3e/%.3e | worst row: A %.3e D %.3e | maxabs A %.3e D %.3e' % (
    q(A,.5), q(A,.99), max(A), q(D,.5), q(D,.99), max(D), max(Ax), max(Dx), max(r['aA'] for r in rows), max(r['aD'] for r in rows)))
print('CMPSUM A/D ratio of per-call mean error p50/p99/max %.2f/%.2f/%.2f | rows with A > 10x D: %d | calls with A==D bit-identical: %d' % (
    q(ratio,.5), q(ratio,.99), max(ratio), sum(r['w10'] for r in rows), sum(1 for r in rows if r['ADx'] == 0.0)))
worst = sorted(rows, key=lambda r: -r['Ax'])[:5]
for r in worst:
    print('CMPSUM worst A: %s n_kv %d n_q %d A mean/max %.3e/%.3e D mean/max %.3e/%.3e' % (r['name'], r['n_kv'], r['n_q'], r['Am'], r['Ax'], r['Dm'], r['Dx']))
