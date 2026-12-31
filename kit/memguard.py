import collections, ctypes, os, re, signal, subprocess as sp, sys, threading, time
WIN = os.name == 'nt'
A = sys.argv[1:]
i = A.index('--') if '--' in A else len(A)
O, CMD = (A[:i], A[i + 1:])
opt = lambda k, d: O[O.index(k) + 1] if k in O else d
CARD, RAM, LOG = (int(opt('--card', 512)), int(opt('--ram', 8192)), opt('--log', ''))
COM, PIN = (int(opt('--commit', 4096)), int(opt('--pinned', 0)))
HOLD, TRACE = (float(opt('--hold', 3)), opt('--trace', ''))
SINCE = [None]
GROW, NEAR = (256, 768)
MARK = ['']
R = {}
T = {}
LOW = {'card': 1 << 40, 'ram': 1 << 40, 'commit': 1 << 40}
HIGH = [0]

def say(*x):
    s = 'GUARD %s ' % time.strftime('%H:%M:%S') + ' '.join(map(str, x))
    print(s, flush=True)
    if LOG:
        open(LOG, 'a', encoding='utf-8').write(s + '\n')

def put(k, v):
    R[k] = v
    T[k] = time.time()

def smi():
    while True:
        time.sleep(60)

def ram():
    while True:
        if WIN:

            class M(ctypes.Structure):
                _fields_ = [('n', ctypes.c_ulong), ('load', ctypes.c_ulong)] + [(x, ctypes.c_ulonglong) for x in ('total', 'avail', 'tp', 'ap', 'tv', 'av', 'ae')]
            m = M()
            m.n = ctypes.sizeof(m)
            ok = ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
            v = m.avail >> 20 if ok else None
            ok and (put('commit', m.ap >> 20), LOW.update(commit=min(LOW['commit'], m.ap >> 20)))
        else:
            v = int(re.search('MemAvailable:\\s+(\\d+)', open('/proc/meminfo').read())[1]) >> 10
        if v is not None:
            put('ram', v)
            LOW['ram'] = min(LOW['ram'], v)
        time.sleep(0.2)

def gpu():
    c = "[Threading.Thread]::CurrentThread.CurrentCulture='en-US'; while($true){ $d=(Get-Counter '\\GPU Adapter Memory(*)\\Dedicated Usage','\\GPU Adapter Memory(*)\\Shared Usage').CounterSamples; $a=($d|?{$_.Path -like '*dedicated*'}|Measure-Object CookedValue -Sum).Sum; $b=($d|?{$_.Path -like '*shared*'}|Measure-Object CookedValue -Sum).Sum; Write-Output ('{0:F0} {1:F0}' -f ($a/1MB),($b/1MB)) }"
    p = sp.Popen(['powershell', '-NoProfile', '-Command', c], stdout=sp.PIPE, stderr=sp.DEVNULL, text=True)
    K.append(p)
    for l in p.stdout:
        w = l.split()
        if len(w) == 2 and all((x.isdigit() for x in w)):
            put('gpu', (int(w[0]), int(w[1])))
            put('card', int(opt('--total', 0)) - int(w[0]))
            LOW['card'] = min(LOW['card'], R['card'])
            TRACE and open(TRACE, 'a').write('%.2f %s %s %s\n' % (time.time(), w[0], w[1], R.get('card')))
            HIGH[0] = max(HIGH[0], int(w[1]))

def end(q):
    if q.poll() is None:
        sp.run(['taskkill', '/F', '/T', '/PID', str(q.pid)], capture_output=True) if WIN else os.killpg(q.pid, signal.SIGKILL)

def judge(h, s0, s00=None):
    """h = [(time, dedicated, shared, card free)] of the last 6 s"""
    if R['card'] < CARD:
        return 'card: %d MiB free, limit %d' % (R['card'], CARD)
    if R['ram'] < RAM:
        return 'RAM: %d MiB free, limit %d' % (R['ram'], RAM)
    if R.get('commit', 1 << 40) < COM:
        return 'commit: %d MiB free, limit %d' % (R['commit'], COM)
    if h and PIN and (s00 is not None) and (h[-1][2] - s00 > PIN + 1024):
        return 'second line: shared memory %d MiB above the start, limit %d + 1024' % (h[-1][2] - s00, PIN)
    if h:
        d, s = h[-1][1:3]
        f = min((x[3] for x in h))
        if f < 2048 and h[-1][3] < 2048 and any((x[1] - d >= 512 and s - x[2] >= 512 for x in h)):
            return 'graphics memory moves into shared memory: dedicated %d -> %d, shared %d -> %d MiB' % (max((x[1] for x in h)), d, min((x[2] for x in h)), s)
        if MARK[0] == 'load' or not (s - s0 >= GROW and (f < NEAR or SINCE[0] is not None)):
            SINCE[0] = None
        elif SINCE[0] is None and HOLD:
            SINCE[0] = h[-1][0]
        elif not HOLD or h[-1][0] - SINCE[0] >= HOLD:
            return 'shared memory grew by %d MiB (from %d) with %d MiB of the card free' % (s - s0, s0, f)
    old = [k for k in NEED if time.time() - T[k] > 10]
    return 'no reading of %s for 10 s' % old if old else ''

def base(h, s0, s00):
    if SINCE[0] is not None and MARK[0] != 'load':
        return s0
    return max(s00, h[-1][2]) if MARK[0] == 'load' or (len(h) > 1 and h[-1][3] >= NEAR and (R['card'] >= NEAR)) else s0

def play(q, hold=0, pin=0):
    """readings (card free, dedicated, shared[, mark]), one a second, through the rules -> "" or the first word of the reason; tests use it too"""
    global PIN, HOLD
    keep = (R.get('card'), PIN, HOLD, dict(R))
    R.setdefault('ram', 1 << 40)
    PIN, HOLD, SINCE[0], MARK[0] = (pin, hold, None, '')
    s0 = s00 = q[0][2]
    h = collections.deque()
    fl = 1 << 40
    w = ''
    for n, (f, d, s, *m) in enumerate(q):
        R['card'] = f
        MARK[0] = m[0] if m else MARK[0]
        h.append((n, d, s, min(fl, f)))
        fl = f
        s0 = max(s00, s) if m and m[0] == 'ready' else base(h, s0, s00)
        while n - h[0][0] > 6:
            h.popleft()
        w = judge(list(h), s0, s00)
        if w:
            break
    R.clear()
    R.update(keep[3])
    PIN, HOLD, SINCE[0], MARK[0] = (keep[1], keep[2], None, '')
    return w.split()[0] if w else ''

def replay():
    q4 = [(31600, 548, 5)] * 3 + [(31600 - i * 2400, 548 + i * 2400, min(11700, i * 1300)) for i in range(1, 11)] + [(6500, 25000, 11700)] * 10 + [(1238, 30482, 11700)] * 10
    pc = [(14923, 17274, 34)] * 3 + [(6000, 26200, 10382)] * 3 + [(1904, 30300, 25704)] * 20
    r9 = [(31100, 542, 8)] * 3 + [(9000, 23100, 14541)] * 3 + [(1193, 30900, 15593)] * 20
    full = [(31600, 676, 8)] * 3 + [(31600 - i * 6000, 676 + i * 6000, 8) for i in range(1, 4)] + [(7000, 25200, 598)] * 9 + [(773, 31400, 598)] * 8
    tight = q4 + [(700, 31000, 11700)] * 5
    got = {'healthy': [play(q4, 3, 11502), play(pc, 3), play(r9, 3), play(full + [(773, 31400, 2212)] + [(773, 31400, 598)] * 5, 3), play(tight + [(700, 31000, 13300)] + [(700, 31000, 11700)] * 5, 3), play(q4 + [(1238, 30482, 11700, 'load')] + [(600, 31100, 11700 + 300 * i) for i in range(9)] + [(600, 31100, 14100, 'ready')] * 9, 3), play(q4 + [(28000, 3000, 3000), (26000, 5000, 12500)] * 3, 3)], 'faults': [play(q4 + [(1900, 29700, 12500)] * 3, 3), play(tight + [(700, 31000, 11700 + 100 * i) for i in range(1, 12)], 3), play(tight + [(700, 31000, 11960)] * 5, 3), play(q4 + [(400, 31300, 11700)], 3), play([(31600, 548, 5)] * 3 + [(9000, 22000, 12600)] * 3, 3, 11502), play(q4 + [(600, 31100, 11700, 'load')] * 3 + [(600, 31100, 13000, 'ready')] + [(600, 31100, 13300)] * 5, 3), play(q4 + [(700, 31000, 11700, 'load'), (900, 30300, 12500)], 3)]}
    say('REPLAY', got)
    return [got['healthy'] == [''] * 7, got['faults'] == ['graphics', 'shared', 'shared', 'card:', 'second', 'shared', 'graphics']]
FL = [1 << 40]
K = []
NEED = ['card', 'ram'] + ['gpu', 'commit'] * WIN

def ready():
    for f in (smi, ram) + ((gpu,) if WIN else ()):
        threading.Thread(target=f, daemon=True).start()
    t = time.time()
    while time.time() - t < 40 and any((k not in R for k in NEED)):
        time.sleep(0.1)
    return [k for k in NEED if k not in R]

def guard(cmd):
    s0 = s00 = R['gpu'][1] if WIN else 0
    say('start: card free', R['card'], 'MiB, RAM free', R['ram'], 'MiB, dedicated and shared', R.get('gpu', 'not Windows'), 'commit free', R.get('commit', 'not Windows'), '| limits: card', CARD, 'RAM', RAM, 'commit', COM, 'shared above the start', PIN + 1024 if PIN else 'no')
    w = judge([], s0)
    if w:
        say('NOT STARTED,', w)
        return 3
    here = os.path.abspath(opt('--loaded', '') or (LOG or 'memguard_%d' % os.getpid()) + '.mark')
    now = os.path.abspath(LOG + '.now') if LOG else ''
    os.path.exists(here) and os.remove(here)
    told = wrote = 0
    new = ''
    if '--loaded' in O:
        MARK[0] = 'load'
        told = time.time()
        say('the server loads: sign 2 rests')
    q = sp.Popen(cmd, env={**os.environ, 'MEMGUARD_MARK': here, 'MEMGUARD_NOW': now}, **{} if WIN else dict(start_new_session=True))
    h = collections.deque()
    last = 0
    while q.poll() is None:
        g = R.get('gpu')
        n = time.time()
        try:
            new = open(here).read().strip() or 'ready'
        except OSError:
            pass
        if new == 'load' and MARK[0] != 'load' and (n - os.path.getmtime(here) < 300):
            MARK[0] = 'load'
            told = n
            say('the program loads: sign 2 rests')
        if MARK[0] == 'load' and (n - told > 300 or (new not in ('load', '') and g and (T['gpu'] > os.path.getmtime(here) + 1))):
            MARK[0] = ''
            s0 = max(s00, g[1]) if g else s0
            say('load over, new zero: shared', g and g[1], 'MiB, card free', R['card'])
        if now and n - wrote > 1:
            wrote = n
            try:
                open(now, 'w').write('%.1f %d %d %d end' % (n, R['card'], *(g or (-1, -1))))
            except OSError:
                pass
        if g and T['gpu'] != last:
            last = T['gpu']
            h.append((n, *g, min(FL[0], R['card'])))
            FL[0] = R['card']
        if h:
            s0 = base(h, s0, s00)
        FL[0] = min(FL[0], R['card'])
        while h and n - h[0][0] > 6:
            h.popleft()
        w = judge(list(h), s0, s00)
        if w:
            end(q)
            say('STOPPED,', w)
            try:
                q.wait(20)
            except Exception:
                pass
            return 3
        time.sleep(0.1)
    return q.returncode
try:
    bad = ready()
    if bad:
        say('NOT STARTED, no reading of', bad)
        sys.exit(4)
    if '--selftest' in O:
        t = [sys.executable, '-c', "import subprocess,sys,time; subprocess.Popen([sys.executable,'-c','import time; time.sleep(30)']); time.sleep(30)"]
        ok = []
        a, RAM0 = (time.time(), RAM)
        ok.append(guard([sys.executable, '-c', 'import time; time.sleep(1)']) == 0)
        q = threading.Timer(1.5, lambda: globals().update(RAM=1 << 40))
        q.start()
        a = time.time()
        ok.append(guard(t) == 3 and time.time() - a < 12)
        RAM = RAM0
        ok += [bool(judge([(0, 9000, 100, 900), (3, 8000, 900, 1900)], 100)), not judge([(0, 9000, 100, 9000), (3, 100, 9000, 20000)], 100)]
        ok += replay()
        say('SELFTEST', 'OK' if all(ok) else 'FAILED %s' % ok)
        sys.exit(0 if all(ok) else 1)
    r = guard(CMD)
    say('end: exit', r, '| lowest free card', LOW['card'], 'MiB, RAM', LOW['ram'], 'MiB, commit', LOW['commit'], 'MiB | highest shared', HIGH[0], 'MiB (pinned RAM counts)')
    sys.exit(r)
finally:
    for p in K:
        p.kill()
