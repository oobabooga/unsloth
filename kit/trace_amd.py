import collections, csv, glob, io, json, lzma, os, re, shutil, signal, subprocess, sys, time
H = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [H, os.environ['F8'] + '/kit']
import qbench as q
PL, O = (json.load(open(sys.argv[1])), os.path.abspath(sys.argv[2]))
os.makedirs(O, exist_ok=True)
A = {a['name']: a for a in PL['arms']}
P = json.load(open(os.environ['F8'] + '/kit/prompts.json'))
csv.field_size_limit(1 << 30)
for i, x in enumerate(P['rounds']):
    x['_r'] = i

def log(*a):
    print(time.strftime('[%H:%M:%S]', time.gmtime()), *a, flush=True)

def rocprof():
    c = [shutil.which('rocprofv3')] + sorted(glob.glob('/opt/rocm*/bin/rocprofv3')) + glob.glob(os.environ['F8'] + '/vprof/**/bin/rocprofv3', recursive=True)
    return next((x for x in c if x), None)

def session(name, how, no):
    arm = q.same_prompt(A[name])
    tag = '%s_%s' % (name, how)
    env = dict(os.environ)
    env.update({k: str(v) for k, v in arm['env'].items()})
    cmd = list(arm['cmd'])
    T = O + '/raw_' + tag
    rows = []
    w = None
    if how == 'k':
        rp = rocprof()
        if not rp:
            log('NO rocprofv3 on this machine')
            return False
        cmd = [rp, '--kernel-trace', '--memory-copy-trace', '--output-format', 'csv', '-d', T, '-o', 't', '--'] + cmd
    if how == 'v':
        env['GGML_VK_PERF_LOGGER'] = '1'
    lf = open('%s/srv_%s_%d.log' % (O, tag, no), 'w')
    p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env, start_new_session=True)
    t = time.time()
    ok = False
    if how == 'r':
        w = subprocess.Popen([sys.executable, '-I', os.environ['F8'] + '/kit/rec8.py', '%s/rec_%s_r%d.jsonl' % (O, tag, no), '--pid', str(p.pid)])
    while time.time() - t < 400 and p.poll() is None:
        if q.health(arm['port'], '/health'):
            ok = True
            break
        time.sleep(1)
    log(tag, 'ready' if ok else 'NO SERVER', '%.0f s' % (time.time() - t))
    bench = open(O + '/rows.jsonl', 'a')
    try:
        if ok:
            ex = arm.get('extra_body') or {}
            q.warmups(arm, arm['port'], ex, lf)
            R = P['rounds']
            one = '\n\nReply with one word.'
            W = [('warm', R[0]['pp8k'] + one, 2), ('pp8k', R[1]['pp8k'] + one, 2), ('pp32k', R[0]['d16k'] + '\n\n' + R[1]['d16k'] + one, 2)] + [('d%d' % i, 'Write about ' + x + '.', 128) for i, x in enumerate(q.MANYP[:6])] + [('d16k', R[2]['d16k'] + '\n\n' + q.ask('d16k', R[2]), 128)]
            for i, (n, txt, k) in enumerate(W):
                time.sleep(1)
                lf.write('[qbench] scen %s start %d\n' % (n, time.monotonic_ns()))
                lf.flush()
                x, _ = q.chat(arm['port'], [{'role': 'user', 'content': txt}], k, ex)
                lf.write('[qbench] scen %s end %d\n' % (n, time.monotonic_ns()))
                lf.flush()
                if not i:
                    continue
                a, b = (x['mono'][0], x['mono'][1]) if k == 2 else (x['mono'][1], x['mono'][2])
                rows.append(dict(w=n, a=a, b=b, n=x['n'], n_prompt=x['n_prompt'], acc=x.get('draft_acc') or 0))
                x.pop('text', 0)
                bench.write(json.dumps(dict(x, arm=tag, round=no, status='ok', scen='d0' if n[0] == 'd' and n != 'd16k' else n)) + '\n')
    except Exception as e:
        log(tag, 'REQUEST FAILED', repr(e)[:200])
        ok = False
    if w:
        w.terminate()
        w.wait()
    tree = {}
    for d in os.listdir('/proc'):
        if d.isdigit():
            try:
                z = open('/proc/%s/stat' % d).read().rsplit(')', 1)[1].split()
                tree[int(d)] = int(z[1])
            except (OSError, IndexError):
                pass
    kids = {p.pid}
    for _ in range(6):
        kids |= {x for x, y in tree.items() if y in kids}

    def srv(x):
        try:
            return any((y.endswith(b'llama-server') for y in open('/proc/%d/cmdline' % x, 'rb').read().split(b'\x00')[:2]))
        except OSError:
            return False
    kids = [x for x in kids if srv(x)]
    for x in kids or [p.pid]:
        try:
            os.kill(x, signal.SIGTERM)
        except OSError:
            pass
    try:
        p.wait(300 if how == 'k' else 40)
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL)
    lf.close()
    bench.write(json.dumps(dict(arm=tag, round=no, status='peak', free_min_mib=None)) + '\n')
    bench.close()
    json.dump(rows, open('%s/win_%s.json' % (O, tag), 'w'))
    time.sleep(3)
    if how == 'k' and ok:
        ok = kernels(tag, T, rows)
        shutil.rmtree(T, ignore_errors=True)
    return ok

def kernels(tag, T, rows):
    E = []
    for f in glob.glob(T + '/**/*kernel_trace.csv', recursive=True) + glob.glob(T + '/**/*memory_copy_trace.csv', recursive=True):
        for r in csv.DictReader(open(f, newline='')):
            n = r.get('Kernel_Name') or 'copy ' + r.get('Direction', '?')
            i = n.rfind('>(')
            n = (n[:i + 1] if i > 0 else n.split('(')[0] or n)[:200]
            E.append((int(r['Start_Timestamp']), int(r['End_Timestamp']), n, 'x'.join((r.get('Grid_Size_' + c, '') for c in 'XYZ')) if r.get('Kernel_Name') else r.get('Bytes', '')))
    E.sort()
    log(tag, 'events', len(E))
    if len(E) < 1000:
        return False
    buf = io.StringIO()
    c = csv.writer(buf)
    c.writerow(['window', 'name', 'start_ns', 'dur_ns', 'grid_or_bytes'])
    hit = 0
    with open('%s/kern_%s.txt' % (O, tag), 'w') as o:
        for r in rows:
            X = [e for e in E if r['a'] <= e[0] < r['b']]
            hit += len(X)
            [c.writerow([r['w'], n, a - r['a'], b - a, g]) for a, b, n, g in X]
            u = r['n_prompt'] / 4096 if r['w'][:2] == 'pp' else max(1, r['n'] - 1 - r['acc'])
            busy = 0
            end = r['a']
            K = collections.defaultdict(lambda: [0, 0])
            for a, b, n, _ in X:
                busy += max(0, b - max(a, end))
                end = max(end, b)
                K[n][0] += 1
                K[n][1] += b - a
            print('== %s: units %.2f, wall %.3f ms, some kernel runs %.3f ms, sum %.3f ms, kernels %.1f per unit' % (r['w'], u, (r['b'] - r['a']) / 1000000.0 / u, busy / 1000000.0 / u, sum((v[1] for v in K.values())) / 1000000.0 / u, len(X) / u), file=o)
            for n, (k, d) in sorted(K.items(), key=lambda x: -x[1][1])[:70]:
                print('%9.1f us %7.2f x  %s' % (d / 1000.0 / u, k / u, n), file=o)
    with lzma.open('%s/ev_%s.csv.xz' % (O, tag), 'wt', preset=3) as h:
        h.write(buf.getvalue())
    log(tag, 'kernels inside the requests', hit)
    return hit > 500
bad = []
for no, x in enumerate(sys.argv[3:]):
    n, _, how = x.partition(':')
    try:
        session(n, how or 'r', no) or bad.append(x)
    except Exception as e:
        log(x, 'FAILED', repr(e)[:300])
        bad.append(x)
log('TRACE_AMD DONE, failed:', bad or 'none')
sys.exit(1 if bad else 0)
