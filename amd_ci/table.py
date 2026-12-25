"""table.py obs_head.json: medians with range, pairs per repeat"""
import json,sys,collections,statistics as st
o=json.load(open(sys.argv[1])); print([x[:260] for x in o['setup']]); R=o['rows']; print(len(R),'rows')
m=lambda v:'-' if not v else f"{st.median(v):.2f} ({min(v):.2f}-{max(v):.2f}) n{len(v)}"
def key(r): return (r['ctx']//1024,r['kind'],r['pause'] if r['kind']=='first' else r['gap'],r['embed'],r['backend']+('/'+r['device'] if r['backend']!='auto' else ''),'cpu model' if r.get('cpu') else '','rolling' if r.get('plain') else '')
G=collections.defaultdict(lambda:collections.defaultdict(list))
for r in R: G[key(r)][r['label']].append(r)
for k in sorted(G,key=str):
    print('\n',k)
    for l in('main','main2','main_t','branch','fix'):
        g=G[k].get(l)
        if not g: continue
        a=[r['asks'] for r in g]
        B=[x[1] for x in a]; line=f"  {l:7s} message before: first token {m([q['first'] for q in B if q['first']])}, to POST {m([q['post'] for q in B if q['post'] is not None])}, read {round(st.median([q['prompt_n'] or 0 for q in B]))}"
        if k[1]=='first':
            C=[x[2] for x in a]; line+=f"\n          compacting: first token {m([q['first'] for q in C if q['first']])}, to POST {m([q['post'] for q in C if q['post'] is not None])}, chunks in front {[q['embedded_in_front'] for q in C]}, compacted {sum(any(c[0] for c in q['cut']) for q in C)}/{len(C)}, read {round(st.median([q['prompt_n'] or 0 for q in C]))}"
        P=[q['pause'] for x in a for q in x[:2] if q.get('pause')]
        if P: line+=f"\n          pause: cpu s {m([p['cpu_s'] for p in P if p['cpu_s'] is not None])}, RAM MiB start {m([p['rss_start'] for p in P])} end {m([p['rss_end'] for p in P])}, longest stall {m([p['stall'] for p in P])}, chunks {[sum(e[3] for e in p['log'] if e[1]=='encode') for p in P][:12]}, loads {[[e[0],e[2],e[3]] for p in P for e in p['log'] if e[1]=='early load'][:6]}"
        W=[r['whole'] for r in g if r.get('whole')]
        if W: line+=f"\n          whole chat: backend cpu s {m([w['cpu_s'] for w in W])}, embedding cpu s {m([w['embed_cpu_s'] for w in W])}, chunks {m([w['chunks'] for w in W])}, cpu s per 1000 chunks {m([w['embed_cpu_s']/w['chunks']*1000 for w in W if w['chunks']])}, longest batch s {m([max(b[1] for b in w['batches']) for w in W if w['batches']])}, sizes {dict(collections.Counter(b[0] for w in W for b in w['batches']).most_common(6))}"
        print(line)
