import concurrent.futures as C, hashlib, json, os, sys, threading, time, urllib.request
H = os.path.dirname(os.path.abspath(__file__))
MD, LG = sys.argv[1:3]
J = json.load(open(H + '/files8.json'))
L = threading.Lock()
T0 = time.time()
GOT = [0]
PS = 1 << 28

def log(*a):
    with L:
        open(LG + '/dl8.log', 'a').write(time.strftime('[%H:%M:%S] ', time.gmtime()) + ' '.join(map(str, a)) + '\n')

def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        while (b := f.read(1 << 24)):
            h.update(b)
    return h.hexdigest()
have = {}
for r, d, fs in os.walk('/root/w/models'):
    if r.startswith(MD):
        continue
    for f in fs:
        p = os.path.join(r, f)
        try:
            if os.path.getsize(p) > 50000000.0:
                have.setdefault(os.path.getsize(p), []).append(p)
        except OSError:
            pass

def piece(u, p, i, size):
    a, b = (i * PS, min(size, (i + 1) * PS) - 1)
    for k in range(12):
        try:
            with urllib.request.urlopen(urllib.request.Request(u, headers={'Range': 'bytes=%d-%d' % (a, b)}), timeout=60) as r, open(p, 'r+b') as f:
                if r.status != 206 and (not (a == 0 and b == size - 1)):
                    raise OSError('status %s' % r.status)
                f.seek(a)
                n = a
                while (x := r.read(1 << 20)):
                    f.write(x)
                    n += len(x)
                    GOT[0] += len(x)
            if n == b + 1:
                with L:
                    open(p + '.list', 'a').write('%d\n' % i)
                return True
        except Exception as e:
            if k > 2:
                log('piece', i, os.path.basename(p), str(e)[:100])
        time.sleep(2 + 3 * k)
    return False
NET = C.ThreadPoolExecutor(32)
CPU = C.ThreadPoolExecutor(6)

def mark(m):
    if all((os.path.exists(MD + '/%s/%s.sha' % (m, f['name'])) for f in J[m]['files'])):
        open(MD + '/' + m + '/OK', 'w').write('ok')

def link(m, f):
    d = MD + '/' + m
    p = d + '/' + f['name']
    os.makedirs(d, exist_ok=True)
    if os.path.exists(p + '.sha') and os.path.exists(p) and (os.path.getsize(p) == f['size']):
        return True
    if not os.path.exists(p):
        for q in have.get(f['size'], []):
            q = os.path.realpath(q)
            if sha(q) == f['sha256']:
                os.link(q, p)
                open(p + '.sha', 'w').write(f['sha256'])
                log('linked', m, f['name'], '<-', q)
                return True
    return False

def begin(m, f):
    p = MD + '/%s/%s' % (m, f['name'])
    t = p + '.part'
    if os.path.exists(p):
        return []
    if not os.path.exists(t + '.list'):
        open(t, 'wb').close()
        os.truncate(t, f['size'])
        open(t + '.list', 'w').close()
    old = set(open(t + '.list').read().split())
    u = 'https://huggingface.co/%s/resolve/%s/%s' % (J[m]['repo'], J[m]['rev'], f['file'])
    return [NET.submit(piece, u, t, i, f['size']) for i in range((f['size'] + PS - 1) // PS) if str(i) not in old]

def finish(m, f, W):
    p = MD + '/%s/%s' % (m, f['name'])
    if not all((w.result() for w in W)):
        return False
    if os.path.exists(p + '.part'):
        os.rename(p + '.part', p)
        os.remove(p + '.part.list')
    ok = sha(p) == f['sha256']
    log('downloaded' if ok else 'SHA WRONG', m, f['name'], '%.1f GB, %.0f MB/s over all so far' % (f['size'] / 1000000000.0, GOT[0] / 1000000.0 / (time.time() - T0)))
    if ok:
        open(p + '.sha', 'w').write(f['sha256'])
        mark(m)
    else:
        os.remove(p)
    return ok
ms = sys.argv[3:] or [m for m in J if m not in ('nq', 'q3')]
Q = [(m, f) for m in ms for f in J[m]['files']]
h = list(CPU.map(lambda x: link(*x), Q))
[mark(m) for m in ms]
B = [(m, f, begin(m, f)) for (m, f), ok in zip(Q, h) if not ok]
R = list(C.ThreadPoolExecutor(6).map(lambda x: (x[0], finish(*x)), B))
for m in ms:
    ok = all((r for k, r in R if k == m))
    log(m, 'OK' if ok else 'NOT COMPLETE')
    if ok:
        open(MD + '/' + m + '/OK', 'w').write('ok')
log('DL DONE %.0f s' % (time.time() - T0))
