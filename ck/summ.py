# SPDX-License-Identifier: AGPL-3.0-only
import sys,re,collections,statistics as st
d=collections.defaultdict(lambda: collections.defaultdict(list)); H=collections.defaultdict(set)
for l in open(sys.argv[1]):
    if not l.startswith('RES '): continue
    k=dict(x.split('=',1) for x in l.split()[1:]); key=(k['isa'],k['cell'],int(k['threads']),int(k['tok']),int(k['miss']),int(k['share']))
    d[key][k['arm']].append(float(k['us_med'])); H[key].add(k['hash'])
for key,a in d.items():
    b=st.median(a['base']); out=[]
    for arm,v in a.items():
        out.append(f"{arm} {st.median(v):.0f}us" + ("" if arm=='base' else f" x{b/st.median(v):.2f}"))
    print(*key,'|',' | '.join(out),'| base spread %.1f%%'%((max(a['base'])-min(a['base']))/b*100),'| hash','same' if len(H[key])==1 else 'DIFF')
