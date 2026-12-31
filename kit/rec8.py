import collections, ctypes as C, glob, json, os, re, signal, sys, threading, time
A = sys.argv[1:]
OUT = A[0]

def opt(k, d=None):
    return A[A.index(k) + 1] if k in A else d
PARENT = int(opt('--parent', 0))
PID = int(opt('--pid', 0))
MODELS = opt('--models', os.environ.get('MD') or '/')
THREADS = '--no-threads' not in A
TICK = os.sysconf('SC_CLK_TCK')
PG = os.sysconf('SC_PAGE_SIZE')
STOP = []
[signal.signal(s, lambda *a: STOP.append(1)) for s in (signal.SIGTERM, signal.SIGINT)]
miss = []

def rd(p, d=None):
    try:
        with open(p) as f:
            return f.read()
    except (OSError, ValueError):
        return d

def num(p):
    x = rd(p)
    try:
        return int(x)
    except (TypeError, ValueError):
        return None

class Util(C.Structure):
    _fields_ = [('gpu', C.c_uint), ('mem', C.c_uint)]

class Mem(C.Structure):
    _fields_ = [('total', C.c_ulonglong), ('free', C.c_ulonglong), ('used', C.c_ulonglong)]

class FV(C.Structure):
    _fields_ = [('id', C.c_uint), ('scope', C.c_uint), ('ts', C.c_longlong), ('lat', C.c_longlong), ('vt', C.c_int), ('ret', C.c_int), ('v', C.c_ulonglong)]
THR = {1: 'idle', 2: 'app_clocks', 4: 'power_cap', 8: 'hw_slowdown', 16: 'sync', 32: 'sw_thermal', 64: 'hw_thermal', 128: 'power_brake', 256: 'display'}

class NV:

    def __init__(self):
        self.n = C.CDLL('nvml.dll' if os.name == 'nt' else 'libnvidia-ml.so.1')
        if self.n.nvmlInit_v2():
            raise OSError('nvmlInit')
        self.h = C.c_void_p()
        i = int((re.findall('\\d+', os.environ.get('CUDA_VISIBLE_DEVICES') or '0') or ['0'])[0])
        c = C.c_uint()
        self.n.nvmlDeviceGetCount_v2(C.byref(c))
        i = i if i < c.value else 0
        if self.n.nvmlDeviceGetHandleByIndex_v2(i, C.byref(self.h)):
            raise OSError('no card')
        b = C.create_string_buffer(96)
        self.n.nvmlDeviceGetName(self.h, b, 96)
        self.name = b.value.decode()
        self.last = {}
        self.sum = {197: 0, 198: 0}
        self.ok = {}
        g, w = (self.u('nvmlDeviceGetMaxPcieLinkGeneration'), self.u('nvmlDeviceGetMaxPcieLinkWidth'))
        self.link = [g, w]
        self.mbs = {1: 250, 2: 500, 3: 985, 4: 1970, 5: 3940, 6: 7560}.get(g, 3940) * (w or 16)
        self.fast()
        if not self.ok.get(197):
            miss.append("PCIe byte counters (driver); link_mbs = the driver's 20 ms sample once a second")
        if not self.ok.get(83):
            miss.append('energy counter')

    def u(self, f, *a):
        x = C.c_uint()
        return x.value if getattr(self.n, f)(self.h, *a, C.byref(x)) == 0 else None

    def fast(self):
        a = (FV * 3)()
        for i, x in enumerate((198, 197, 83)):
            a[i].id = x
        self.n.nvmlDeviceGetFieldValues(self.h, 3, a)
        o = []
        for x in a:
            self.ok[x.id] = x.ret == 0 and x.v > 0
            if not self.ok[x.id]:
                o.append(None)
                continue
            if x.id == 83:
                o.append(round(x.v / 1000, 2))
                continue
            if x.id in self.last:
                self.sum[x.id] += (x.v - self.last[x.id]) % 2 ** 32
            self.last[x.id] = x.v
            o.append(round(self.sum[x.id] / 1000000.0, 2))
        return o

    def slow(self):
        r = {}
        x = Util()
        m = Mem()
        t = C.c_ulonglong()
        if self.n.nvmlDeviceGetUtilizationRates(self.h, C.byref(x)) == 0:
            r.update(use=x.gpu, mem_use=x.mem)
        if self.n.nvmlDeviceGetMemoryInfo(self.h, C.byref(m)) == 0:
            r.update(vram_mib=m.used >> 20, free_mib=m.free >> 20)
        r.update(core_mhz=self.u('nvmlDeviceGetClockInfo', 1), mem_mhz=self.u('nvmlDeviceGetClockInfo', 2), temp=self.u('nvmlDeviceGetTemperature', 0), gen=self.u('nvmlDeviceGetCurrPcieLinkGeneration'), width=self.u('nvmlDeviceGetCurrPcieLinkWidth'))
        p = self.u('nvmlDeviceGetPowerUsage')
        r['watt'] = p and round(p / 1000, 1)
        if self.n.nvmlDeviceGetCurrentClocksThrottleReasons(self.h, C.byref(t)) == 0:
            r['limits'] = [v for k, v in THR.items() if t.value & k]
        if not self.ok.get(197):
            r['link_mbs'] = [round((self.u('nvmlDeviceGetPcieThroughput', k) or 0) / 1000) for k in (1, 0)]
        return r

class AMD:

    def __init__(self):
        c = [(num(d + '/mem_info_vram_total') or 0, d) for d in glob.glob('/sys/class/drm/card[0-9]*/device') if os.path.exists(d + '/gpu_busy_percent')]
        if not c:
            raise OSError('no Radeon')
        self.d = max(c)[1]
        self.name = 'Radeon ' + (rd(self.d + '/device') or '').strip()
        self.h = (glob.glob(self.d + '/hwmon/hwmon*') or [''])[0]
        self.link = [(rd(self.d + '/current_link_speed') or '').strip(), num(self.d + '/current_link_width')]
        self.mbs = 0
        self.bw = None
        self.kfd = [os.path.basename(x) for x in glob.glob('/sys/class/kfd/kfd/topology/nodes/*')]
        if os.path.exists(self.d + '/pcie_bw'):
            threading.Thread(target=self.pcie, daemon=True).start()
        else:
            miss.append('bytes over the link (this Radeon has no pcie_bw; sdma_us_c = time of the copy engines instead)')

    def pcie(self):
        while 1:
            x = (rd(self.d + '/pcie_bw') or '').split()
            time.sleep(0.05)
            if len(x) != 3:
                miss.append('pcie_bw empty')
                return
            self.bw = [round(int(v) * int(x[2]) / 1000000.0, 1) for v in x[:2]]
            self.sum = [a + b for a, b in zip(getattr(self, 'sum', [0, 0]), self.bw)]

    def fast(self):
        return [*getattr(self, 'sum', [None, None]), None]

    def slow(self):
        d, h = (self.d, self.h)
        g = lambda n, k: (lambda v: v and round(v / k))(num(n))
        r = dict(use=num(d + '/gpu_busy_percent'), mem_use=num(d + '/mem_busy_percent'), vram_mib=g(d + '/mem_info_vram_used', 2 ** 20), gtt_mib=g(d + '/mem_info_gtt_used', 2 ** 20), core_mhz=g(h + '/freq1_input', 1000000.0), mem_mhz=g(h + '/freq2_input', 1000000.0), watt=g(h + '/power1_average', 1000000.0) or g(h + '/power1_input', 1000000.0), temp=g(h + '/temp1_input', 1000.0))
        t = num(d + '/mem_info_vram_total')
        r['free_mib'] = t and r['vram_mib'] is not None and (t >> 20) - r['vram_mib']
        r['link_mbs'] = self.bw
        return r

    def proc(self, pids):
        r = {}
        for p in pids:
            for f in glob.glob('/sys/class/kfd/kfd/proc/%d/sdma_*' % p):
                r['sdma_us_c'] = r.get('sdma_us_c', 0) + (num(f) or 0)
            seen = set()
            for f in FDS.get(p, []):
                x = rd('/proc/%d/fdinfo/%s' % (p, f)) or ''
                k = re.search('drm-client-id:\\s*(\\d+)', x)
                if not k or k[1] in seen:
                    continue
                seen.add(k[1])
                for e, v in re.findall('drm-engine-(\\w+):\\s*(\\d+) ns', x):
                    r['eng_%s_ms_c' % e] = round(r.get('eng_%s_ms_c' % e, 0) + int(v) / 1000000.0, 1)
        return r
FDS = {}

def drmfds(pids):
    for p in pids:
        if p not in FDS or time.time() - T0 < 60 or int(time.time()) % 30 == 0:
            o = []
            try:
                for f in os.listdir('/proc/%d/fd' % p):
                    try:
                        if '/dri/' in os.readlink('/proc/%d/fd/%s' % (p, f)):
                            o.append(f)
                    except OSError:
                        pass
            except OSError:
                pass
            FDS[p] = o

def stat(p):
    x = rd('/proc/%s/stat' % p)
    if not x:
        return None
    a, b = x.rsplit(')', 1)
    b = b.split()
    return (a.split('(', 1)[1], b)

def table():
    return {int(p): s for p in os.listdir('/proc') if p.isdigit() for s in [stat(p)] if s}

def engine():
    if PID:
        return PID
    k = [p for p, s in table().items() if int(s[1][1]) == PARENT and int(s[1][3]) == p and (p != os.getpid())]
    return max(k, key=lambda p: int(stat(p)[1][19])) if k else 0
KIDS = os.path.exists('/proc/self/task/%d/children' % os.getpid())
EXTRA = set()

def tree(root, n=[0]):
    n[0] += 1
    o, k = ({root}, [root])
    if not KIDS or n[0] % 10 == 1:
        t = table()
        o = {p for p, s in t.items() if int(s[1][3]) == root or p == root}
        m = 1
        while m:
            a = {p for p, s in t.items() if int(s[1][1]) in o} - o
            o |= a
            m = len(a)
        EXTRA.clear()
        EXTRA.update(o)
        return sorted(o)
    while k:
        p = k.pop()
        try:
            T = os.listdir('/proc/%d/task' % p) if len(o) < 40 else []
        except OSError:
            continue
        for t in T[:64]:
            for c in (rd('/proc/%d/task/%s/children' % (p, t)) or '').split():
                if int(c) not in o:
                    o.add(int(c))
                    k.append(int(c))
    return sorted(o | {p for p in EXTRA if os.path.exists('/proc/%d' % p)})
ST = {'VmRSS': 'rss', 'RssAnon': 'anon', 'RssFile': 'file', 'RssShmem': 'shmem', 'VmLck': 'locked', 'VmPin': 'pinned', 'VmSwap': 'swap'}

def procs(pids):
    r = collections.Counter()
    e = {}
    busy = []
    for p in pids:
        s = stat(p)
        if not s:
            continue
        b = s[1]
        cpu = (int(b[11]) + int(b[12])) / TICK
        r['cpu_c'] += cpu
        r['sys_c'] += int(b[12]) / TICK
        r['majflt_c'] += int(b[9])
        r['minflt_c'] += int(b[7])
        r['threads'] += int(b[17])
        e['%s:%d' % (s[0], p)] = round(cpu, 2)
        for l in (rd('/proc/%d/status' % p) or '').splitlines():
            k, _, v = l.partition(':')
            if k in ST:
                r[ST[k] + '_mib'] += int(v.split()[0]) // 1024
        for l in (rd('/proc/%d/io' % p) or '').splitlines():
            k, v = l.split(': ')
            if k in ('read_bytes', 'write_bytes', 'rchar'):
                r[{'read_bytes': 'disk_rd_mb_c', 'write_bytes': 'disk_wr_mb_c', 'rchar': 'read_call_mb_c'}[k]] += round(int(v) / 1000000.0, 1)
        if THREADS and cpu > 0.5:
            try:
                T = os.listdir('/proc/%d/task' % p)
            except OSError:
                continue
            for t in T[:600]:
                y = stat('%d/task/%s' % (p, t))
                if y:
                    busy.append((int(y[1][11]) + int(y[1][12]), y[0], t, p, y[1][0], y[1][36]))
    return (r, e, busy)

def ctx(p, t):
    x = re.findall('ctxt_switches:\\s*(\\d+)', rd('/proc/%d/task/%s/status' % (p, t)) or '')
    return [int(v) for v in x]

def disks():
    o = {}
    for l in open('/proc/diskstats'):
        x = l.split()
        n = x[2]
        if os.path.exists('/sys/block/' + n) and (not re.match('loop|ram|zram|dm-|md|sr|nbd', n)) and int(x[3]):
            o[n] = [int(x[3]), round(int(x[5]) * 512 / 1000000.0, 1), int(x[7]), round(int(x[9]) * 512 / 1000000.0, 1), int(x[12])]
    return o

def cgroup():
    r = {}
    for k, v in (l.split() for l in (rd('/sys/fs/cgroup/cpu.stat') or '').splitlines()):
        if k in ('usage_usec', 'nr_throttled', 'throttled_usec'):
            r[{'usage_usec': 'cpu_c', 'nr_throttled': 'stopped_n_c', 'throttled_usec': 'stopped_s_c'}[k]] = int(v) if k == 'nr_throttled' else round(int(v) / 1000000.0, 2)
    for k, v in (l.split() for l in (rd('/sys/fs/cgroup/memory.stat') or '').splitlines()):
        if k in ('anon', 'file', 'shmem'):
            r[k + '_mib'] = int(v) >> 20
        if k in ('pgmajfault', 'workingset_refault_file'):
            r[k + '_c'] = int(v)
    for k in ('cpu', 'io', 'memory'):
        x = re.search('some .*total=(\\d+)', rd('/sys/fs/cgroup/%s.pressure' % k) or rd('/proc/pressure/' + k) or '')
        if x:
            r['wait_%s_s_c' % k] = round(int(x[1]) / 1000000.0, 2)
    return r

def ram():
    m = {l.split(':')[0]: int(l.split()[1]) // 1024 for l in open('/proc/meminfo')}
    return {k.lower() + '_mib': m.get(k) for k in ('MemAvailable', 'MemFree', 'Cached', 'Mlocked', 'Shmem', 'SwapFree')}

def cpus():
    q = (rd('/sys/fs/cgroup/cpu.max') or 'max 1').split()
    n = len(os.sched_getaffinity(0))
    return n if q[0] == 'max' else min(n, int(q[0]) / int(q[1]))

def main():
    global T0
    T0 = time.time()
    g = None
    for K in () if os.environ.get('REC8_NOCARD') else (NV, AMD):
        try:
            g = K()
            break
        except (OSError, AttributeError):
            pass
    if not g:
        miss.append('graphics card counters')
    e = 0
    while not e and time.time() - T0 < 300 and (not STOP):
        e = engine()
        time.sleep(0 if e else 0.2)
        if PARENT and (not os.path.exists('/proc/%d' % PARENT)):
            return
    if not e:
        return
    if not rd('/proc/%d/io' % e):
        miss.append('/proc/PID/io (disk bytes of the engine)')
    hz = float(opt('--fast') or 0) or (min(12, max(4, g.mbs * 1000000.0 / (0.7 * 2 ** 32))) if isinstance(g, NV) and g.ok.get(197) else 4)
    if isinstance(g, NV) and g.ok.get(197) and (g.mbs * 1000000.0 / hz > 2 ** 32):
        miss.append('above %d MB/s to the card the byte counter can turn over unseen' % (2 ** 32 * hz / 1000000.0))
    head = dict(head=1, t=round(T0, 3), engine=e, cmd=(rd('/proc/%d/cmdline' % e) or '').replace('\x00', ' ')[:1500], card=g and g.name, link_max=g and g.link, fast_hz=round(hz, 1), cpus=round(cpus(), 1), models=MODELS, missing=miss)
    f = open(OUT, 'w')
    f.write(json.dumps(head) + '\n')
    f.flush()
    fast = []
    P = tree(e)
    nxt = time.time()
    sec = nxt
    me0 = 0
    n = 0
    lines = []
    while not STOP and os.path.exists('/proc/%d' % e) and ((stat(e) or ('', 'Z'))[1][0] != 'Z'):
        c = 0
        for p in P:
            s = stat(p)
            if s:
                c += (int(s[1][11]) + int(s[1][12])) / TICK
        t = time.time()
        fast.append([round(t, 3), *(g.fast() if g else [None] * 3), round(c, 2)])
        if t >= sec:
            sec = max(sec + 1, t + 0.5)
            P = tree(e)
            r, per, busy = procs(P)
            busy.sort(reverse=True)
            r = {k: round(v, 2) for k, v in r.items()}
            if isinstance(g, AMD):
                drmfds(P)
            row = dict(t=round(t, 3), disk=disks(), ram=ram(), eng=r, cpu=per, box=cgroup(), gpu=dict(g.slow(), **g.proc(P) if isinstance(g, AMD) else {}) if g else None, fast=fast, rec_cpu_c=round(sum(os.times()[:2]), 2))
            old = getattr(main, 'old', {})
            d = sorted(busy, key=lambda x: old.get(x[2], 0) - x[0])[:12]
            main.old = {x[2]: x[0] for x in busy}
            row['thr'] = [[x[1], int(x[2]), x[0] / TICK, x[4], *ctx(x[3], x[2])] for x in {y[2]: y for y in busy[:6] + d}.values()][:12]
            f.write(json.dumps(row, separators=(',', ':')) + '\n')
            fast = []
            n += 1
            if n % 5 == 0:
                f.flush()
        nxt = max(nxt + 1 / hz, time.time())
        time.sleep(max(0, nxt - time.time()))
    if fast:
        f.write(json.dumps(dict(t=fast[-1][0], fast=fast, end=1)) + '\n')
    f.close()
main()
