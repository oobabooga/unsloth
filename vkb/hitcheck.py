"""Read default GGML_VK_PERF_LOGGER=1 stderr. No GPU use.
Usage: python3 hitcheck.py bench_off.err.log [bench_on.err.log]
Supply equal repetitions of pp8192, ub512, standard per-graph logging.
"""
import re, sys
from pathlib import Path
from collections import Counter
def graphs(path):
    records = []
    for part in Path(path).read_text(errors="replace").split("Vulkan Timings:")[1:]:
        d = {}
        for op,n,us in re.findall(r'^(.+?): (\d+) x [0-9.]+ us = ([0-9.]+) us',part.split("Total time:")[0],re.M):
            d[op] = int(n),float(us)
        def mm(k):
            return sum(n for op,(n,us) in d.items() if re.fullmatch(
                rf'MUL_MAT_ID (?:nvfp4|q8_0) m=2304 n=8 k={k} n_expert=128 batch=512',op))
        if mm(2304) or mm(1152):
            assert mm(2304)==mm(1152)==48,(path,mm(2304),mm(1152))
            records.append(d)
    assert records and len(records)%16==0,(path,len(records))
    return records
def counts(records):
    return Counter({op:sum(d.get(op,(0,0))[0] for d in records) for op in set().union(*records)})
if __name__=="__main__":
    assert 2<=len(sys.argv)<=3
    a=graphs(sys.argv[1])
    x=counts(a)
    assert not x['SITU SCALE']
    print(f'OFF {len(a)} complete ub512 graphs, {48*len(a)} packed projections, zero SITU')
    if len(sys.argv)==3:
        b=graphs(sys.argv[2])
        y=counts(b)
        assert len(a)==len(b)
        assert all(d.get('SITU SCALE',(0,0))[0]==48 for d in b), "expected 48 actual SITU SCALE per 512-token graph"
        for op,per in [('MUL',2),('SCALE',4),('TANH',2),('SIGMOID',1)]:
            assert x[op]-y[op]==per*48*len(a),(op,x[op],y[op],per*48*len(a))
        print(f'ON {len(b)} complete graphs, {y["SITU SCALE"]} SITU, nine-op deltas matched')
