# isa.py OUT: compare the RADV disassembly of two runs as multisets of instruction lines (addresses and test output dropped)
import collections, re, sys
def load(n):
    c = collections.Counter()
    for l in open(f'{sys.argv[1]}/isa_{n}.txt', errors='replace'):
        m = re.match(r'\s+([svb]_\w+|ds_\w+|buffer_\w+|global_\w+|image_\w+|scratch_\w+|flat_\w+|lds_\w+)\b(.*?)(\s*;.*|//.*)?$', l)
        if m: c[re.sub(r'\s+', ' ', (m.group(1) + m.group(2)).strip())] += 1
    return c
b = load('base')
print('ISA base instruction lines', sum(b.values()))
for n in ('base2', 'fix', 'loop'):
    x = load(n); d = sum(((b - x) + (x - b)).values()); print(f'ISA base vs {n}: {sum(x.values())} lines, {d} differ', 'IDENTICAL' if d == 0 and b else '')
