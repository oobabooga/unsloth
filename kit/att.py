import collections, csv, glob, json, os, re, shutil, signal, subprocess, sys, time
H = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, H)
import qbench as q
PL = json.load(open(sys.argv[1]))
O = os.path.abspath(sys.argv[2])
os.makedirs(O, exist_ok=True)
R = json.load(open(H + '/prompts.json'))['rounds']
csv.field_size_limit(1 << 30)
A = {a['name']: a for a in PL['arms']}
ROWS = open(O + '/rows.jsonl', 'a')

def log(*a):
    print(time.strftime('[%H:%M:%S]', time.gmtime()), *a, flush=True)

def plain(c):
    o = []
    skip = False
    for i, x in enumerate(c):
        if skip:
            skip = False
            continue
        if x == '--model-draft' or x.startswith('--spec-'):
            skip = i + 1 < len(c) and (not str(c[i + 1]).startswith('--'))
            continue
        if x == '--no-spec-draft-backend-sampling':
            continue
        o.append(str(x))
    return o
R_ENV = {k: v for k, v in A['U']['env'].items()}
ARMS = {'R': dict(A['U'], cmd=plain(A['U']['cmd']), env=dict(R_ENV, GGML_HIP_FA_STEP_SKIP='1')), 'R0': dict(A['U'], cmd=plain(A['U']['cmd']), env=R_ENV), 'V': dict(A['U_vk'], cmd=plain(A['U_vk']['cmd'])), 'Rd': dict(A['U'], env=dict(R_ENV, GGML_HIP_FA_STEP_SKIP='1')), 'Vd': A['U_vk']}
L15 = R[0]['d16k']
L60 = '\n\n'.join((x['d16k'] for x in R[:4]))
ASK = '\n\nIgnore what stands above. Write an original story of about 600 words about '
CELLS = [('new', 'Write an original story of about 600 words about a lighthouse keeper.', 256), ('new', 'Write an original story of about 600 words about a train journey.', 256), ('a15k', L15 + ASK + 'a harbour town.', 256), ('a15k', L15 + ASK + 'a mountain village.', 256), ('a60k', L60 + ASK + 'a river ship.', 256), ('a60k', L60 + ASK + 'an old clock.', 256)]

def rocprof():
    c = [shutil.which('rocprofv3')] + sorted(glob.glob('/opt/rocm*/bin/rocprofv3')) + glob.glob(os.environ['F8'] + '/vprof/**/bin/rocprofv3', recursive=True)
    return next((x for x in c if x), None)

def run(name, how, no):
    arm = q.same_prompt(ARMS[name])
    tag = '%s_%s_%d' % (name, how, no)
    env = dict(os.environ)
    env.update({k: str(v) for k, v in arm['env'].items()})
    cmd = list(arm['cmd'])
    T = O + '/raw_' + tag
    if how == 'k':
        rp = rocprof()
        if not rp:
            log('NO rocprofv3')
            return False
        cmd = [rp, '--kernel-trace', '--output-format', 'csv', '-d', T, '-o', 't_%pid%', '--'] + cmd
    if how == 'v':
        env['GGML_VK_PERF_LOGGER'] = '1'
    lf = open('%s/srv_%s.log' % (O, tag), 'w')
    p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env, cwd=arm.get('cwd'), start_new_session=True)
    t = time.time()
    ok = False
    win = []
    while time.time() - t < 400 and p.poll() is None:
        if q.health(arm['port'], arm.get('health', '/health'), arm.get('health_key')):
            ok = True
            break
        time.sleep(1)
    log(tag, 'ready' if ok else 'NO SERVER', '%.0f s' % (time.time() - t))
    if ok:
        ex = arm.get('extra_body') or {}
        q.chat(arm['port'], [{'role': 'user', 'content': 'Write a few words about rain.'}], 32, ex)
        for i, (c, txt, n) in enumerate(CELLS if how == 'n' else [CELLS[0], CELLS[2], CELLS[4]]):
            lf.write('[att] %s %d start\n' % (c, i))
            lf.flush()
            x, text = q.chat(arm['port'], [{'role': 'user', 'content': txt}], n if how == 'n' else 65, ex)
            lf.write('[att] %s %d end\n' % (c, i))
            lf.flush()
            tm = x.get('tim') or {}
            ROWS.write(json.dumps(dict(arm=name, how=how, no=no, cell=c, i=i, ms=tm.get('predicted_per_token_ms'), n=tm.get('predicted_n'), prompt=x.get('n_prompt'), cached=x.get('cached'), pp=tm.get('prompt_per_second'), sha=x.get('sha'), drafted=tm.get('draft_n'), kept=tm.get('draft_n_accepted'))) + '\n')
            ROWS.flush()
            log(tag, c, 'ms per token', tm.get('predicted_per_token_ms'), 'of', tm.get('predicted_n'), 'prompt', x.get('n_prompt'), x.get('sha'))
            win.append((c, x['mono'][1], x['mono'][2], x['n']))
    kids = subprocess.run(['pgrep', '-g', str(os.getpgid(p.pid)) if p.poll() is None else '0', '-x', 'llama-server'], capture_output=True, text=True).stdout.split()
    for k in kids or [str(p.pid)]:
        try:
            os.kill(int(k), signal.SIGTERM)
        except OSError:
            pass
    try:
        p.wait(300 if how == 'k' else 60)
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL)
    lf.close()
    time.sleep(3)
    if how == 'k' and ok:
        ok = kernels(tag, T, win)
        shutil.rmtree(T, ignore_errors=True)
    return ok

def kernels(tag, T, win):
    E = []
    for f in glob.glob(T + '/**/*kernel_trace.csv', recursive=True):
        for r in csv.DictReader(open(f, newline='')):
            E.append((int(r['Start_Timestamp']), int(r['End_Timestamp']) - int(r['Start_Timestamp']), re.sub('\\(.*', '', r['Kernel_Name'])[:160], 'x'.join((r['Grid_Size_' + c] for c in 'XYZ'))))
    E.sort()
    log(tag, 'kernels', len(E))
    hit = 0
    with open('%s/kern_%s.txt' % (O, tag), 'w') as o:
        for c, a, b, n in win:
            X = [e for e in E if a <= e[0] < b]
            hit += len(X)
            K = collections.defaultdict(list)
            for e in X:
                K[e[2], e[3]].append(e[1])
            u = max(1, n - 1)
            print('== %s: %d tokens, kernels %.3f ms per token, %.1f per token' % (c, u, sum((e[1] for e in X)) / 1000000.0 / u, len(X) / u), file=o)
            for (k, g), v in sorted(K.items(), key=lambda y: -sum(y[1]))[:60]:
                v.sort()
                print('%9.1f us %6.2f x  median %7.1f us  %s  grid %s' % (sum(v) / 1000.0 / u, len(v) / u, v[len(v) // 2] / 1000.0, k, g), file=o)
    return hit > 500
bad = [x for x, r in [(x, run(*x.split(':'), i)) for i, x in enumerate(sys.argv[3:])] if not r]
log('ATT DONE, failed:', bad or 'none')
sys.exit(1 if bad else 0)
