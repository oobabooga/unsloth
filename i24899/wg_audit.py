# wg_audit.py PROBE MODELDIR OUT [regex]: largest group count per pipeline at two context lengths, straight line to 1M cells
import glob, os, re, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
P, MD, OUT = sys.argv[1:4]; rx = re.compile(sys.argv[4] if len(sys.argv) > 4 else '.')
N = tuple(map(int, os.environ.get('AUDIT_N', '4096,8192,16384').split(','))); LIM = 65535
def run(m):
    n = os.path.basename(m)[:-5]; r = {}
    for k in N:
        env = dict(os.environ, GGML_VK_TEST_WG_LOG='1', PROBE_CTX=str(4*k + 4096), PROBE_T='2', LP_NUM_THREADS='2')
        lg = f'{OUT}/wg_{n}_{k}.log'
        try: rc = subprocess.run([P, m, 'Vulkan0', 'q8_0', '512', 'wg', str(k), f'{OUT}/x_{n}'], stdout=open(lg, 'w'), stderr=subprocess.STDOUT, env=env, timeout=int(os.environ.get("AUDIT_T", "420"))).returncode
        except subprocess.TimeoutExpired: rc = 'timeout'
        t = open(lg, errors='replace').read()
        w = {a: tuple(map(int, b)) for a, *b in re.findall(r'^WGMAX (\S+) (\d+) (\d+) (\d+)$', t, re.M)}
        r[k] = (rc, [x for x in ('CKPT STEP', 'WG RESTORE', 'WG SHIFT', 'CP STEP') if x + ' OK' in t], w, [l for l in t.splitlines() if 'GGML_ASSERT' in l or 'WGOVER' in l][:2])
    return n, r
ms = [m for m in sorted(glob.glob(MD + '/*.gguf')) if rx.search(os.path.basename(m))]
with ThreadPoolExecutor(4) as ex:
    for n, r in ex.map(run, ms):
        print(f'MODEL {n}: ' + ' '.join(f'{k}:rc{r[k][0]}{"/".join(x.split()[-1] for x in r[k][1])}' for k in N), *[x for k in N for x in r[k][3]], flush=True)
        a, b, c = (r[k][2] for k in N)
        for p in c:
            for i in range(3):
                x, y, z = a.get(p, (0,)*3)[i], b.get(p, (0,)*3)[i], c[p][i]
                if z > y >= x and z > 4:
                    e = z + (z - y)/(N[2] - N[1])*(1048576 - N[2])
                    print(f'  GROW {p} axis {"xyz"[i]}: {x} {y} {z} -> at 1M cells {e:.0f} {"OVER" if e > LIM else ""}', flush=True)
