import glob, json, os, re, shutil, signal, subprocess, sys, time, urllib.request
F8, MD, KIND = (os.environ['F8'], os.environ['MD'], os.environ['KIND'])
H = os.path.dirname(os.path.abspath(__file__))
O = F8 + '/out'
SH = os.path.realpath(F8 + '/shome')
DEAD = float(os.environ.get('DEADLINE') or time.time() + 10000000.0)
SHORT = os.environ.get('F8_SHORT') == '1'
ROUNDS = int(os.environ.get('F8_ROUNDS') or (2 if SHORT else 3))
FJ = json.load(open(H + '/files8.json'))
ORDER = os.environ.get('F8_MODELS', 'q4 nemo qn mg ink g26 e2b ds').split()
os.environ.update(QB_NDEC='256', QB_WARM_PP8K='1')
sys.path.insert(0, H)
import qbench
EX = {'chat_template_kwargs': {'enable_thinking': False}}
MOE = {'q4', 'g26', 'ink', 'nemo', 'qn', 'ds'}
SIDE = {'q4': (None, 'draft-mtp', '2'), 'mg': ('dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf', 'draft-dflash', '3'), 'ink': ('dspark-Inkling-2-Mini-Q8_0.gguf', 'draft-dspark', '2'), 'g26': ('mtp-gemma-4-26B-A4B-it.gguf', 'draft-mtp', '3'), 'e2b': ('mtp-gemma-4-E2B-it.gguf', 'draft-mtp', '3'), 'nemo': ('mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf', 'draft-mtp', '2'), 'qn': ('mtp-Qwen3.8-Flash-Next-Q8_0.gguf', 'draft-mtp', '2'), 'ds': ('dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf', 'draft-dspark', '2')}
ENVKEEP = re.compile('^(GGML|LLAMA|GGUF|HSA|HIP|ROCR|ROCBLAS|HIPBLASLT|AMD|GPU_|RADV|MESA|CUDA_)')
PY, EXE = (F8 + '/venv_cap/bin/python', '')
LIB = lambda b, e: dict(e, LD_LIBRARY_PATH=(os.environ['PLAY_LIB'] + ':' if os.environ.get('PLAY_LIB') else '') + F8 + '/bins/' + b)
SLD = SH + '/.local/state/strata/launch'
def sterm():
    t = sorted(glob.glob(SH + '/.local/share/strata/terminal/0.1.*'))[-1]
    return (t, t + '/python/bin/python3.12')
def wipe_chats():
    return ['sh', '-c', 'rm -rf %s/.local/state/strata/conversations' % SH]
def senv():
    return dict(HOME=SH)
def ram():
    return int(float(os.environ.get('F8_RAM_GB') or 0) * 1000000000.0) or int(open('/proc/meminfo').read().split()[1]) * 1024
def read_files(f):
    subprocess.run(['cat', *f], stdout=subprocess.DEVNULL)
class Later(Exception):
    pass
def log(*a):
    print(time.strftime('[%H:%M:%S]', time.gmtime()), *a, flush=True)
def J(p, d=None):
    return json.load(open(p)) if os.path.exists(p) else d
def dump(p, x):
    json.dump(x, open(p + '.new', 'w'), indent=1)
    os.replace(p + '.new', p)
def need(s, what):
    if time.time() + s > DEAD:
        raise Later('%s needs %d s, %d left' % (what, s, DEAD - time.time()))
def nv():
    q = subprocess.run(['nvidia-smi', '-i', '0', '--query-gpu=memory.used,memory.free,memory.total,utilization.gpu', '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=20).stdout.split(',')
    return [int(x) for x in q]
if KIND == 'nv':
    qbench.amd_gpu = lambda: (max(0, nv()[0] - int(os.environ.get('QB_VRAM_BASE', '0'))), nv()[3])
    qbench.amd_free = lambda: nv()[1]
def idle():
    v = []
    for _ in range(10):
        v.append(qbench.amd_gpu())
        time.sleep(1)
    os.environ['QB_VRAM_BASE'] = str(min((x[0] for x in v)) + int(os.environ.get('QB_VRAM_BASE', '0')))
    log('idle check: used MiB, busy %:', sorted(set(v)), 'load', os.getloadavg()[0])
    return max((x[1] for x in v)) <= 10
DROP = {'-m', '--model', '--port', '--alias', '--slot-save-path', '--api-key-file', '--video-ffmpeg-dir', '--host'}
def cap(m, sfx='', extra=(), b='u', senv=None, st='unsloth'):
    com = open(F8 + '/' + st + '/COMMIT_OK').read().strip()
    p = F8 + '/U_%s%s.json' % (m, sfx)
    d = J(p)
    if d and d['commit'] == com:
        return d
    need(150, 'Studio plan')
    out = O + '/cap/%s%s_%s.json' % (m, sfx, com[:8])
    os.makedirs(O + '/cap', exist_ok=True)
    env = LIB(b, dict(os.environ, **senv or {}))
    try:
        qa, qb = open('/sys/fs/cgroup/cpu.max').read().split()
        phys = cores()
        if qa != 'max' and int(qa) / int(qb) >= 0.9 * phys:
            env['F8_NOQUOTA'] = '1'
            log('container CPU quota left out of the plan')
    except (OSError, ValueError):
        pass
    with open(out[:-5] + '.log', 'w') as f:
        subprocess.run([PY, '-X', 'utf8', H + '/studio_argv_real.py', '--studio', F8 + '/' + st + '/studio/backend', '--fakebin', F8 + '/bins/%s/llama-server' % b + EXE, '--model', MD + '/%s/%s' % (m, FJ[m]['main']), '--ctx', '0', '--label', m + sfx, '--out-json', out, *extra], stdout=f, stderr=subprocess.STDOUT, timeout=1200, env=env)
    r = J(out, {})
    if not r.get('argv'):
        log('NO PLAN FROM STUDIO', m, str(r.get('err'))[:300], open(out[:-5] + '.log').read()[-300:])
        return None
    a, c, i = (r['argv'][1:], [], 0)
    while i < len(a):
        if a[i] in DROP:
            i += 2
            continue
        c.append(a[i])
        i += 1
    d = dict(commit=com, argv=c, env={k: v for k, v in (r.get('env_added') or {}).items() if ENVKEEP.match(k)}, warn=r['backend'].get('last_load_warning'))
    dump(p, d)
    shutil.copy(p, O)
    log('Studio', m, ' '.join(c), '| env', d['env'])
    return d
def val(c, f, d=None):
    return c[c.index(f) + 1] if f in c else d
def ours(m):
    c = J(F8 + '/U_%s.json' % m)['argv']
    t = val(c, '--spec-type', '') or ''
    k = next((x for x in ('mtp', 'dflash2', 'dflash', 'dspark') if 'draft-' + x in t), 'none')
    return dict(ctx=val(c, '-c') or val(c, '--ctx-size') or '0', par=val(c, '--parallel', '1'), kv=val(c, '--cache-type-k') or 'f16', draft=k, n=val(c, '--spec-draft-n-max', '0') if k != 'none' else '0', spill='--moe-cache-mib' in c or '--n-cpu-moe' in c or val(c, '--fit') == 'on')
def key(m):
    o = ours(m)
    return '%s_%s_%s_%s%s' % (o['ctx'], o['par'], o['kv'], o['draft'], o['n'])
def cores():
    t = open(O + '/host.txt').read()
    g = lambda x: int(re.search(x, t).group(1))
    return max(1, g('Core\\(s\\) per socket:\\s+(\\d+)') * g('Socket\\(s\\):\\s+(\\d+)'))
def nthreads():
    try:
        q, p = open('/sys/fs/cgroup/cpu.max').read().split()
        return cores() if q == 'max' else max(1, min(cores(), int(int(q) / int(p))))
    except (OSError, ValueError):
        return cores()
def lflags():
    return set(re.findall('(?<![\\w-])(--?[a-zA-Z][\\w-]*)', open(O + '/help_l.txt', errors='replace').read()))
def nval(c, i):
    return 1 if i + 1 < len(c) and (not c[i + 1].startswith('-') or re.fullmatch('-\\d+', c[i + 1])) else 0
def lsame(m):
    UF, c, out, drop, i = (lflags(), J(F8 + '/U_%s.json' % m)['argv'], [], [], 0)
    while i < len(c):
        n = nval(c, i)
        (out if c[i] in UF else drop).extend(c[i:i + 1 + n])
        i += 1 + n
    if val(out, '--moe-cache-mib') == 'auto':
        i = out.index('--moe-cache-mib')
        out[i:i + 2] = ['--moe-cache-fit']
    if '--device' in out:
        i = out.index('--device')
        del out[i:i + 2]
    return ([x.replace('Mini-Q8_0_Old.gguf', 'Mini-Q8_0.gguf') for x in out], drop)
def lcand(m):
    st = lsame(m)[0]
    d, ty, n = SIDE[m]
    o = ours(m)
    com = ['--parallel', o['par'], '--flash-attn', 'on', '--no-context-shift', '-c', o['ctx'], '--jinja', '--metrics', '--threads', str(nthreads())] + (['--kv-unified'] if '--kv-unified' in st else [])
    for f in ('--reasoning', '--chat-template-kwargs', '--verbosity', '--cache-type-k', '--cache-type-v'):
        if f in st:
            com += [f, val(st, f)]
    if '--no-mmproj-auto' in st:
        com += ['--no-mmproj-auto']
    dr = []
    for f in ('--model-draft', '--spec-type', '--spec-draft-n-max', '--spec-draft-n-ubatch'):
        if f in st:
            dr += [f, val(st, f)]
    if not dr or 'draft-' not in ' '.join(dr):
        dr = (['--model-draft', MD + '/%s/%s' % (m, d)] if d else []) + ['--spec-type', ty, '--spec-draft-n-max', n]
    ub = ['-b', '2048', '-ub', '2048']
    c = {}
    fit = ['--fit', 'on']
    mc = ['--moe-cache-fit']
    sh = lambda x: ['--moe-cache-cpu-share', x]
    if m in MOE and o['spill']:
        c = dict(cachefit=com + mc + dr, cachefit_nodraft=com + mc, cachefit_share5=com + mc + sh('0.5') + dr, cachefit_share0=com + mc + sh('0') + dr, fit=com + fit + dr)
        x = val(st, '--moe-cache-mib')
        if x and x.isdigit():
            c['mib'] = com + fit + ['--moe-cache-mib', x] + ub + dr
        if m == 'ds':
            c = {k: c[k] for k in ('cachefit', 'cachefit_nodraft', 'cachefit_share5')}
    else:
        c = dict(fit=com + fit + dr, fit_ub2048=com + fit + ub + dr, fit_nodraft=com + fit + ub)
    if m in MOE and (not o['spill']):
        c.update(cachefit=com + mc + dr, cachefit_share5=com + mc + sh('0.5') + dr)
    if val(dr, '--spec-draft-n-max', '3') != '3':
        k = 'cachefit' if 'cachefit' in c else 'fit'
        x = list(c[k])
        x[x.index('--spec-draft-n-max') + 1] = '3'
        c[k + '_n3'] = x
    if int(o['ctx']) > 65536 * int(o['par']):
        for k in ('cachefit', 'fit'):
            if k in c:
                x = list(c[k])
                x[x.index('-c') + 1] = str(65536 * int(o['par']))
                c[k + '_ctx64k'] = x
    return c
def llama(name, b, m, argv, env=None, warm=False):
    if '--threads' not in argv and '-t' not in argv:
        argv = argv + ['--threads', str(nthreads())]
    return dict(name=name, cmd=[F8 + '/bins/%s/llama-server' % b + EXE, '-m', MD + '/%s/%s' % (m, FJ[m]['main']), '--host', '127.0.0.1', '--port', '18431'] + argv, port=18431, ready_s=2400, extra_body=EX, env=LIB(b, env or {}), studio_warm=warm)
FAM = {'q4': ('qwen4-35b-a3b', 'UD-Q4_K_XL', 'qwen4-35b-a3b'), 'mg': ('glimmer', 'UD-Q4_K_XL', 'glimmer')}
OWN = {'nemo': ['--family', 'nemochonk', '--model', 'GSQ-RCO-IQ2_XXS'], 'qn': ['--family', 'qwen', '--model', 'IQ2_XS']}
SCAND = {'q4': {'auto': [], 'mtp': ['--mtp', 'on'], 'dflash2': ['--drafting', 'dflash2']}, 'mg': {'auto': [], 'mtp': ['--mtp', 'on']}, 'ink': {'auto': [], 'dflash2': ['--drafting', 'dflash2']}}
if KIND == 'amd' and os.environ.get('FAM') == 'gfx120X':
    SCAND['ink']['dflash2_fast'] = ['--drafting', 'dflash2', '--fast-kernels']
def stbin(*a, **k):
    return subprocess.run([SH + '/.local/bin/strata', *a], stdin=subprocess.DEVNULL, env=dict(os.environ, HOME=SH, PATH=SH + '/.local/bin:' + os.environ['PATH'], **k.pop('env', {})), **k)
def loaded():
    try:
        return json.load(urllib.request.urlopen('http://127.0.0.1:8090/health', timeout=5)).get('loaded') is True
    except Exception:
        return False
def skill():
    stbin('launch', '--stop', stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=120)
    time.sleep(3)
    for p in subprocess.run(['pgrep', '-f', '[s]erve.server'], capture_output=True, text=True).stdout.split():
        try:
            os.kill(int(p), signal.SIGKILL)
        except OSError:
            pass
    time.sleep(3)
def slaunch(m, tag, args, env=None):
    p, bad = (F8 + '/S_%s_%s.json' % (m, tag), O + '/strata_no_%s_%s.txt' % (m, tag))
    if os.path.exists(p) or os.path.exists(bad):
        return os.path.exists(p)
    need(600, 'Strata set-up')
    L = SLD
    os.makedirs(O + '/strata_saved', exist_ok=True)
    for f in glob.glob(L + '/*.json'):
        shutil.move(f, '%s/strata_saved/%d_%s' % (O, time.time(), os.path.basename(f)))
    cmd = ['launch', *args, '--data-dir', SH + '/strata/data', '--no-api-key', '--yes', '--no-tui', '--port', '8090', '--vision', 'off']
    t = time.time()
    lg = O + '/strata_setup_%s_%s.log' % (m, tag)
    with open(lg, 'w') as f:
        f.write('strata ' + ' '.join(cmd) + '\n')
        f.flush()
        try:
            rc = stbin(*cmd, stdout=f, stderr=subprocess.STDOUT, timeout=3000, env=env or {}).returncode
        except subprocess.TimeoutExpired:
            rc = 'timeout'
    up = False
    while rc == 0 and (not up) and (time.time() - t < 3300):
        up = loaded()
        time.sleep(3)
    skill()
    N = [f for f in glob.glob(L + '/*.json') if 'choices' not in f]
    tail = open(lg, errors='replace').read()[-900:]
    if not up or not N:
        open(bad, 'w').write('rc %s loaded %s\n%s' % (rc, up, tail))
        log('STRATA', m, tag, 'NOT STARTED rc', rc, '|', ' '.join(tail.split())[-400:])
        return False
    c = J(max(N, key=os.path.getmtime))
    c['f8_cmd'] = 'strata ' + ' '.join(cmd)
    c['f8_env'] = env or {}
    dump(p, c)
    shutil.copy(p, O)
    log('Strata', m, tag, '%.0f s' % (time.time() - t), ' '.join(map(str, c.get('args') or []))[-700:])
    return True
def place(m):
    if m in FAM:
        d = SH + '/strata/data/models/' + FAM[m][2]
        os.makedirs(d, exist_ok=True)
        for f in FJ[m]['files']:
            if 'UD-' in f['name'] and (not os.path.exists(d + '/' + f['name'])):
                os.link(MD + '/%s/%s' % (m, f['name']), d + '/' + f['name'])
        return ['--family', FAM[m][0], '--model', FAM[m][1]]
    return ['--model-path', MD + '/%s/%s' % (m, FJ[m]['main'])]
def fell(d, a='S'):
    return [r for r in rows(d) if r['arm'][0] == a and r['status'] in ('ok', 'empty_reply') and (not r.get('n'))]
def q4_copy(d):
    if os.path.exists(F8 + '/Q4_COPY') or not fell(d):
        return False
    v = O + '/void_q4_inplace_%d' % time.time()
    os.makedirs(v)
    log("q4: Strata's engine died while serving our file in place; again with its own switch STRATA_QWEN4_DIRECT_GGUF=0. Rows kept in", v)
    for f in glob.glob(F8 + '/S_q4_*.json') + glob.glob(F8 + '/PICK_q4_*.json'):
        shutil.move(f, v)
    for x in glob.glob(O + '/probe_q4_*') + [O + '/main_q4']:
        if not os.path.exists(x + '/rows.jsonl'):
            continue
        shutil.copy(x + '/rows.jsonl', v + '/' + os.path.basename(x) + '.jsonl')
        k = [l for l in open(x + '/rows.jsonl') if json.loads(l)['arm'][0] != 'S']
        open(x + '/rows.jsonl', 'w').writelines(k)
        for f in ('PLAN.json', 'COMPLETE'):
            if os.path.exists(x + '/' + f):
                os.remove(x + '/' + f)
    shutil.rmtree(SH + '/strata/data/packs/qwen4-35b-a3b-ud-q4_k_xl', ignore_errors=True)
    open(F8 + '/Q4_COPY', 'w').write('1')
    return True
def strata(m):
    base = place(m)
    o = ours(m)
    k = key(m)
    env = {}
    if m not in SCAND:
        slaunch(m, 'ourfile', base)
        if m in OWN and (not SHORT):
            slaunch(m, 'own', OWN[m])
        return
    if m == 'q4' and (os.path.exists(F8 + '/Q4_COPY') or not slaunch(m, 'auto', base)):
        env = {'STRATA_QWEN4_DIRECT_GGUF': '0'}
        shutil.rmtree(SH + '/strata/data/packs/qwen4-35b-a3b-ud-q4_k_xl', ignore_errors=True)
        log('q4: its default set-up did not load, now with its own switch STRATA_QWEN4_DIRECT_GGUF=0')
    for t, a in SCAND[m].items():
        slaunch(m, t + ('_copy' if env else ''), base + a, env)
    kv = {'f16': 'fp16', 'bf16': 'fp16', 'q8_0': {'q4': 'int8', 'mg': 'q8_0', 'ink': 'k8v8' if KIND == 'nv' else 'fp8'}[m]}.get(o['kv'], o['kv'])
    n = str(int(o['n']) + 1)
    dr = {'q4': {'mtp': ['--mtp', 'on', '--set', 'spec=' + n], 'dflash': ['--drafting', 'dflash2', '--set', 'spec=' + n]}.get(o['draft'], ['--mtp', 'off', '--drafting', 'off']), 'mg': ['--mtp', 'on'] if o['draft'] == 'dflash' else ['--mtp', 'off'], 'ink': ['--draft', 'off']}[m]
    t = 'same_' + k
    q = F8 + '/S_%s_%s.json' % (m, t)
    if not os.path.exists(q) and (not slaunch(m, t, base + dr + ['--context', o['ctx'], '--kv', kv], env)):
        if slaunch(m, 'samebase_' + k, base + dr, env):
            c = J(F8 + '/S_%s_samebase_%s.json' % (m, k))
            a = list(c['args'])
            f = next((x for x in ('--max-context', '--max-ctx', '--ctx', '--context') if x in a), None)
            if f:
                a[a.index(f) + 1] = o['ctx']
            if '--kv' in a:
                a[a.index('--kv') + 1] = kv
            else:
                a += ['--kv', kv]
            for x in ('args', 'args_written', 'args_derived'):
                if isinstance(c.get(x), list):
                    c[x] = a
            c['f8_patched'] = [f, o['ctx'], '--kv', kv]
            dump(q, c)
    c = J(q)
    if m == 'mg' and c and (o['draft'] == 'dflash') and c.get('glimmer_draft') and (not c.get('f8_ourdraft')):
        old = c['glimmer_draft']
        f = MD + '/mg/' + SIDE['mg'][0]
        c = json.loads(json.dumps(c).replace(json.dumps(old)[1:-1], f))
        c['f8_ourdraft'] = [old, f]
        dump(q, c)
        shutil.copy(q, O)
def sarm(name, m, tag):
    c = J(F8 + '/S_%s_%s.json' % (m, tag))
    c['log'] = '%s/strata_%s_%s.engine.log' % (O, m, name)
    p = F8 + '/cfg_%s_%s.json' % ({'mg': 'mg30'}.get(m, m), name)
    dump(p, c)
    T, spy = sterm()
    return dict(name=name, cmd=[spy, '-m', 'serve.server', '--engine', 'strata', '--config', p, '--host', '127.0.0.1', '--port', '8090', '--parallel', str(c.get('parallel') or 1)], cwd=T, port=8090, health_key='loaded', ready_s=2400, extra_body=EX, env=dict(c.get('f8_env') or {}, **senv()), pre=wipe_chats())
P = None
def prompts():
    global P
    if P:
        return P
    P = json.load(open(H + '/prompts.json'))
    R = P['rounds']
    n = len(R)
    for i, r in enumerate(R):
        r.setdefault('pp60k', qbench.long_prompt(P, i))
        r.setdefault('pp8kw', R[(i + 2) % n]['pp8k'])
        r.setdefault('pp12k', 'Reading piece %d, shortened.\n\n' % (i + 1) + r['d16k'][:int(len(r['d16k']) * 0.77)])
        r.setdefault('pp16k', 'One long piece, number %d, in full.\n\n' % (i + 1) + r['d16k'])
        r.setdefault('pp32k', 'Long reading %d: two chapters follow.\n\n' % (i + 1) + R[(i + 1) % n]['d16k'] + '\n\n' + r['d16k'])
    return P
def rows(d):
    return [json.loads(x) for x in open(d + '/rows.jsonl')] if os.path.exists(d + '/rows.jsonl') else []
def done(d):
    return {(r['arm'], r['round']) for r in rows(d) if r['status'] in ('peak', 'no_server')}
def start(m, arm, d, rnd, scen):
    if (arm['name'], rnd) in done(d):
        return
    T = J(F8 + '/secs.json', {})
    k = '%s/%s' % (m, arm['name'].split('@')[0])
    est = T.get(k) or 1.7 * __import__('statistics').median([v for x, v in T.items() if x.startswith(m + '/')] or [250 if m not in ('qn', 'ds') else 700])
    need(est * 1.15 + 30, 'start of %s %s' % (m, arm['name']))
    f = sorted(glob.glob(MD + '/%s/*.gguf' % m)) if not arm['name'].startswith('S') else [x for x in glob.glob(SH + '/strata/data/**/*', recursive=True) if x in json.dumps(arm) + open(arm['cmd'][arm['cmd'].index('--config') + 1]).read() and os.path.isfile(x)]
    f = [x for x in f if '_Old' not in x and 'mmproj' not in x]
    if f and sum(map(os.path.getsize, f)) < 0.6 * ram():
        read_files(f)
    os.environ['QB_ASK16'] = 'story' if m == 'ink' else ''
    os.makedirs(d, exist_ok=True)
    t = time.time()
    log('start', m, arm['name'], 'round', rnd, ','.join(scen))
    lk = open('%s/link_%s_r%d.txt' % (d, arm['name'], rnd), 'w')
    lp = None
    if KIND == 'nv' and '/probe_' not in d:
        lp = subprocess.Popen(['nvidia-smi', 'dmon', '-i', '0', '-s', 't', '-d', '1', '-o', 'DT'], stdout=lk, stderr=subprocess.DEVNULL)
    rec = None
    ra = (os.environ.get('REC8') or (open(H + '/REC8').read() if os.path.exists(H + '/REC8') else 'all')).split()
    if ('all' in ra or arm['name'] in ra) and os.name != 'nt' and ('/probe_' not in d) and os.path.exists(H + '/rec8.py'):
        rec = subprocess.Popen([sys.executable, '-I', H + '/rec8.py', '%s/rec_%s_r%d.jsonl' % (d, arm['name'], rnd), '--parent', str(os.getpid()), '--models', MD], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        with open(d + '/rows.jsonl', 'a') as rf:
            qbench.launch(dict(arm), d, rnd, prompts(), scen, rf)
    finally:
        if lp:
            lp.kill()
            lp.wait()
        if rec:
            rec.terminate()
            rec.wait()
        lk.close()
    T[k] = round(time.time() - t)
    dump(F8 + '/secs.json', T)
    if arm['name'].startswith('S'):
        skill()
def gm(x):
    x = [v for v in x if v]
    return __import__('math').exp(sum((__import__('math').log(v) for v in x)) / len(x)) if x else 0
def score(d):
    V = {}
    for r in rows(d):
        if r['status'] == 'ok':
            V.setdefault(r['arm'], {}).setdefault(r['scen'], []).append(r.get('pp') if r['scen'].startswith('pp') else r.get('dec'))
    med = lambda x: sorted([v for v in x if v] or [0])[len([v for v in x if v]) // 2]
    return {a: dict(write=gm([med(v.get('d0', [])), med(v.get('chat', []))]) if v.get('d0') and v.get('chat') else 0, pp=med(v.get('pp8k', [])), pp32=med(v.get('pp32k', []))) for a, v in V.items()}
PROBE_S = float(os.environ.get('PROBE_S') or 640)
def probe(m):
    k = key(m)
    d = O + '/probe_%s_%s' % (m, k)
    p = F8 + '/PICK_%s_%s.json' % (m, k)
    if os.path.exists(p):
        return J(p)
    C = lcand(m)
    os.environ['QB_WARM_PP8K'] = '0'
    os.environ['QB_GIVEUP'] = '300' if m == 'ds' else '60'
    sc = ['pp8k', 'd0', 'chat']
    try:
        PR = PRI = ['cachefit', 'cachefit_nodraft', 'cachefit_ctx64k', 'mib', 'fit', 'fit_nodraft', 'cachefit_share5', 'cachefit_n3', 'fit_n3', 'fit_ub2048', 'cachefit_share0', 'fit_ctx64k']
        if not (m in MOE and ours(m)['spill']):
            PR = PRI = ['fit', 'fit_nodraft'] + PR
        l = [('L_' + n, None) for n in sorted(C, key=lambda n: (PRI.index(n.split('~')[0]) if n.split('~')[0] in PRI else 99, n))]
        t = [('S_' + x, x) for x in sorted((os.path.basename(x)[len('S_%s_' % m):-5] for x in glob.glob(F8 + '/S_%s_*.json' % m)), key=lambda x: (not x.startswith('auto'), x)) if not x.startswith(('same', 'own', 'ourfile'))]
        Q = [x for i in range(max(len(l), len(t))) for x in l[i:i + 1] + t[i:i + 1]]
        used = lambda: sum((v for k, v in J(F8 + '/secs.json', {}).items() if k.startswith(m + '/') and k.split('/')[1] in {n for n, _ in Q}))
        for i, (n, x) in enumerate(Q):
            if i > 1 and used() > PROBE_S and ((n, 0) not in done(d)) and (not (x and os.path.exists(F8 + '/Q4_COPY'))):
                log('PROBE', m, 'over after %d s, not tried:' % used(), n)
                continue
            start(m, sarm(n, m, x) if x else llama(n, 'l', m, C[n[2:]]), d, 0, sc)
    finally:
        os.environ['QB_WARM_PP8K'] = '1'
        os.environ.pop('QB_GIVEUP')
    if m == 'q4' and q4_copy(d):
        strata(m)
        return probe(m)
    s = score(d)
    L = {a: v for a, v in s.items() if a[0] == 'L' and v['write']}
    S = {a: v for a, v in s.items() if a[0] == 'S' and v['write']}
    pick = dict(scores=s, cand=C)
    if L:
        b = max(L, key=lambda a: L[a]['write'])
        q = max(L, key=lambda a: L[a]['pp'])
        pick['L'] = b[2:]
        if L[q]['pp'] > 1.15 * L[b]['pp']:
            pick['Lp'] = q[2:]
    if S:
        pick['S'] = max(S, key=lambda a: S[a]['write'])[2:]
    dump(p, pick)
    shutil.copy(p, O)
    log('PICK', m, {x: pick.get(x) for x in ('L', 'Lp', 'S')}, json.dumps(s))
    return pick
def arms(m):
    k = key(m)
    pk = J(F8 + '/PICK_%s_%s.json' % (m, k))
    u = J(F8 + '/U_%s.json' % m)
    o = ours(m)
    C = pk['cand']
    A = [llama('U', 'u', m, u['argv'], u['env'], True), llama('U2', 'u', m, u['argv'], u['env'], True)]
    if pk.get('L'):
        A.append(llama('L', 'l', m, C[pk['L']]))
    if pk.get('Lp'):
        A.append(llama('Lp', 'l', m, C[pk['Lp']]))
    if not SHORT:
        A.append(llama('L_same', 'l', m, lsame(m)[0]))
    if pk.get('S'):
        A.append(sarm('S', m, pk['S']))
    if os.path.exists(F8 + '/S_%s_same_%s.json' % (m, k)):
        A.append(sarm('S_same', m, 'same_' + k))
    if os.path.exists(F8 + '/S_%s_own.json' % m):
        A.append(sarm('S_own', m, 'own'))
    if m == 'e2b' and u['env'].get('GGML_CUDA_HOST_SYNC') == 'block':
        c = list(u['argv'])
        c[c.index('--threads') + 1] = str(nthreads())
        A.append(llama('U_free', 'u', m, c, dict(u['env'], GGML_CUDA_HOST_SYNC='default'), True))
    v = J(F8 + '/U_%s_vk.json' % m)
    w = J(F8 + '/U_%s_new.json' % m)
    if w:
        A.append(llama('U_new', 'un', m, w['argv'], w['env'], True))
    if v:
        A.append(llama('U_vk', 'uvk', m, v['argv'], v['env'], True))
    if m == 'ink' and o['draft'] != 'none' and any((a['name'] == 'S_same' for a in A)):
        c, i, x = (u['argv'], 0, [])
        while i < len(c):
            if c[i] == '--model-draft' or c[i].startswith('--spec-'):
                i += 1 + nval(c, i)
                continue
            x.append(c[i])
            i += 1
        A.append(llama('U_nd', 'u', m, x, u['env'], True))
    return A
SCEN = ['pp8k', 'pp32k', 'pp60k', 'd0', 'd16k', 'chat', 'many']
def matrix(m, scen=None):
    A = arms(m)
    d = O + '/main_' + m
    com = J(F8 + '/U_%s.json' % m)['commit']
    pm = d + '/PLAN.json'
    old = J(pm)
    o = ours(m)
    new = {a['name']: a['cmd'] for a in A}
    if old and any((new.get(a['name'], a['cmd']) != a['cmd'] for a in old['arms'])):
        log(m, 'the launches have changed: earlier rows go to void_')
        os.rename(d, O + '/void_%s_%d' % (m, time.time()))
        old = None
    os.makedirs(d, exist_ok=True)
    dump(pm, dict(commit=com, ours=o, dropped=lsame(m)[1], arms=A))
    sc = scen or [s for s in SCEN if not (s == 'pp60k' and int(o['ctx']) / (1 if '--kv-unified' in A[0]['cmd'] else int(o['par'])) < 62000)]
    for r in range(ROUNDS + 1):
        if r == ROUNDS:
            z = score(d)
            x, y = (z.get('U', {}), z.get('U2', {}))
            far = [k for k in ('write', 'pp') if x.get(k) and y.get(k) and (abs(x[k] / y[k] - 1) > 0.03)]
            if ROUNDS != 2 or not far:
                break
            log(m, 'third round: our launch and its repeat differ by more than 3 % in', far)
        for a in A[r % len(A):] + A[:r % len(A)]:
            start(m, a, d, r, sc if r == 0 or m != 'ds' else ['pp8k', 'd0', 'chat'])
    bad = [r for r in rows(d) if r['status'] not in ('ok', 'peak', 'prompt')]
    open(d + '/COMPLETE', 'w').write(json.dumps([a['name'] for a in A]))
    log('MATRIX COMPLETE', m, 'not ok:', [(r['arm'], r['round'], r['status'], r.get('scen'), str(r.get('err'))[:80]) for r in bad][:12])
HOLD = 'import sys, time, torch\nt = int(sys.argv[1]); k = []; torch.cuda.init()\nfor _ in range(400):\n    f = torch.cuda.mem_get_info()[0] >> 20\n    if f <= t: break\n    k.append(torch.empty(max(1, min(f - t, 512)) << 20, dtype=torch.uint8, device="cuda"))\nprint("free", torch.cuda.mem_get_info()[0] >> 20, flush=True); time.sleep(36000)\n'
def mmfetch(m):
    x = (J(H + '/sx.json', {}).get('_mm') or {}).get(m)
    if not x or os.environ.get('DRY'):
        return
    p = F8 + '/mm/%s/%s' % (m, x[2])
    os.makedirs(os.path.dirname(p), exist_ok=True)
    import hashlib
    for _ in range(3):
        if os.path.exists(p) and os.path.getsize(p) == x[3]:
            if os.path.exists(p + '.ok') or hashlib.sha256(open(p, 'rb').read()).hexdigest() == x[4]:
                open(p + '.ok', 'w').write('ok')
                return
            os.remove(p)
        subprocess.run(['curl', '-fsSL', '--retry', '5', '-o', p, 'https://huggingface.co/%s/resolve/%s/%s' % tuple(x[:3])], timeout=1500)
def go():
    return os.path.exists(H + '/GO_U')
def main(what):
    M = [m for m in ORDER if os.path.exists(MD + '/%s/OK' % m)]
    go = globals()['go']()
    log(what, 'models here:', M, '| matrix allowed:', go)
    for m in M:
        try:
            cap(m)
            if KIND == 'amd' and os.path.exists(F8 + '/bins/uvk/OK'):
                cap(m, '_vk', (), 'uvk')
            if os.path.exists(F8 + '/bins/un/OK'):
                cap(m, '_new', (), 'un')
        except Later:
            raise
        except Exception as e:
            log('cap', m, 'FAULT', repr(e)[:300])
    if what == 'prep':
        return
    if not idle():
        log('BADHOST: the card is busy with nothing of ours running')
        return
    left = False
    for m in M:
        if not os.path.exists(F8 + '/U_%s.json' % m):
            left = True
            continue
        if m in ('nq', 'q3'):
            pass
            os.makedirs(O + '/main_' + m, exist_ok=True)
            open(O + '/main_%s/COMPLETE' % m, 'w').write('[]')
            continue
        try:
            cf = O + '/main_%s/COMPLETE' % m
            have = J(cf, []) if os.path.exists(cf) else []
            if m == 'q4' and q4_copy(O + '/main_q4'):
                have = []
            if not have or (os.path.exists(F8 + '/U_%s_vk.json' % m) and 'U_vk' not in have) or (os.path.exists(F8 + '/U_%s_new.json' % m) and 'U_new' not in have) or (m == 'e2b' and 'U_free' not in have and (J(F8 + '/U_e2b.json')['env'].get('GGML_CUDA_HOST_SYNC') == 'block')):
                strata(m)
                probe(m)
                if go:
                    matrix(m)
                else:
                    left = True
            pass
            os.environ.pop('QB_CT', None)
            if m == 'e2b' and KIND == 'amd':
                pass
        except Later as e:
            log('later:', m, e)
            left = True
            break
        except Exception as e:
            import traceback
            log(m, 'FAULT', traceback.format_exc()[-900:])
            left = True
    if go and (not left) and (len(M) == len(ORDER)):
        open(O + '/ALL_DONE', 'w').write('ok')
if __name__ == '__main__':
    try:
        main(sys.argv[1])
    except Later as e:
        log('later:', e)
