# SPDX-License-Identifier: AGPL-3.0-only
import base64, json, os, re, signal, statistics as st, struct, subprocess, sys, threading, time, urllib.request, zlib
R = os.environ.get('GATE_ROOT', '.')
OUT = os.environ.get('LEAN_OUT', R + '/out')
FAKE = os.environ.get('GATE_FAKE') == '1'
PORT = 18461
HARD = float(os.environ.get('GATE_HARD', 'inf'))
T_END = time.time() + 60 * float(os.environ.get('GATE_MAX_MIN', '600'))
P = json.load(open(R + '/PLANS.json', encoding='utf-8'))
TX = json.load(open(R + '/box/prompts.json', encoding='utf-8'))['rounds']
BIN = {'r142': R + '/bins/r142', 'rnew': R + '/bins/rnew'}
AMD = os.environ.get('GATE_AMD') == '1'
NOVRAM = os.environ.get('GATE_NOVRAM') == '1'
EXE = '.exe' if os.name == 'nt' else ''
ONLY = [x for x in os.environ.get('GATE_CELLS', '').split(',') if x]
FREE = {'24': None, '16': 16236 if AMD else 15900, '12': 11900, '32': None, '16full': None}
GROUP = []
WARM = 'The history of the printing press shows how a single technical change can reshape a society. Summarize this in one sentence.'

def log(*a):
    print(time.strftime('[%H:%M:%S]'), *a, flush=True)

def http(path, body=None, timeout=1800):
    r = urllib.request.Request('http://127.0.0.1:%d%s' % (PORT, path), data=None if body is None else json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(r, timeout=timeout) as h:
        return json.loads(h.read().decode('utf-8', 'replace'))

def png():
    w, h = (448, 224)
    raw = b''
    for y in range(h):
        raw += b'\x00' + b''.join((b'\xe0\x10\x10' if (x - 112) ** 2 + (y - 112) ** 2 < 70 ** 2 else b'\x10 \xe0' if 280 < x < 400 and 52 < y < 172 else b'\xff\xff\xff' for x in range(w)))
    c = lambda t, d: struct.pack('>I', len(d)) + t + d + struct.pack('>I', zlib.crc32(t + d))
    return base64.b64encode(b'\x89PNG\r\n\x1a\n' + c(b'IHDR', struct.pack('>IIBBBBB', w, h, 8, 2, 0, 0, 0)) + c(b'IDAT', zlib.compress(raw)) + c(b'IEND', b'')).decode()

def chat(msgs, n, **kw):
    b = {'messages': msgs, 'max_tokens': n, 'temperature': 0, 'top_p': 1, 'seed': 1, 'stream': True, 'stream_options': {'include_usage': True}}
    b.update(kw)
    r = urllib.request.Request('http://127.0.0.1:%d/v1/chat/completions' % PORT, data=json.dumps(b).encode(), headers={'Content-Type': 'application/json'})
    t0 = time.time()
    f = l = None
    txt, think, tools, use, tm = ([], [], {}, {}, {})
    with urllib.request.urlopen(r, timeout=1800) as h:
        for x in h:
            x = x.decode('utf-8', 'replace').strip()
            if not x.startswith('data:') or x == 'data: [DONE]':
                continue
            j = json.loads(x[5:])
            use = j.get('usage') or use
            tm = j.get('timings') or tm
            if j.get('error'):
                raise RuntimeError(str(j['error'])[:300])
            for c in j.get('choices') or []:
                d = c.get('delta') or {}
                for t in d.get('tool_calls') or []:
                    q = tools.setdefault(t.get('index', 0), {'name': '', 'arguments': ''})
                    fn = t.get('function') or {}
                    q['name'] += fn.get('name') or ''
                    q['arguments'] += fn.get('arguments') or ''
                if d.get('content') or d.get('reasoning_content') or d.get('tool_calls'):
                    l = time.time()
                    f = f or l
                    txt.append(d.get('content') or '')
                    think.append(d.get('reasoning_content') or '')
    e = time.time()
    k = use.get('completion_tokens') or 0
    np_ = use.get('prompt_tokens') or 0
    tt = (f or e) - t0
    return {'ttft': round(tt, 4), 'n': k, 'n_prompt': np_, 'srv_n_prompt': tm.get('prompt_n'), 'dec': round((k - 1) / (l - f), 2) if f and l and (l > f) and (k > 1) else None, 'pp': round(np_ / tt, 1) if tt > 0 else None, 'wall': round(e - t0, 3), 't0': t0, 't1': e, 'draft_n': tm.get('draft_n'), 'draft_acc': tm.get('draft_n_accepted'), 'text': ''.join(txt), 'think': ''.join(think), 'tools': list(tools.values())}
U = lambda s: [{'role': 'user', 'content': s}]
NOTHINK = {'chat_template_kwargs': {'enable_thinking': False}}
SCHEMA = {'type': 'object', 'properties': {'name': {'type': 'string'}, 'age': {'type': 'integer'}, 'city': {'type': 'string'}, 'hobbies': {'type': 'array', 'items': {'type': 'string'}, 'minItems': 3, 'maxItems': 3}}, 'required': ['name', 'age', 'city', 'hobbies'], 'additionalProperties': False}
TOOL = [{'type': 'function', 'function': {'name': 'get_weather', 'description': 'Current weather of a city', 'parameters': {'type': 'object', 'properties': {'city': {'type': 'string'}, 'unit': {'type': 'string', 'enum': ['celsius', 'fahrenheit']}}, 'required': ['city', 'unit']}}}]

def smi_free():
    if NOVRAM:
        return None
    if not AMD:
        return int(subprocess.run(['nvidia-smi', '-i', '0', '--query-gpu=memory.free', '--format=csv,noheader,nounits'], capture_output=True, text=True).stdout.split()[0])
    import glob
    v = [(int(open(d + '/mem_info_vram_total').read()), int(open(d + '/mem_info_vram_used').read())) for d in glob.glob('/sys/class/drm/card*/device') if os.access(d + '/mem_info_vram_total', os.R_OK)]
    t, u = max(v)
    return t - u >> 20

def cells(r, vision, emit):
    x = TX[r % len(TX)]
    y = TX[(r + 2) % len(TX)]

    def cell(name, fn, long=False):
        if ONLY and name not in ONLY:
            return
        try:
            row = fn()
            s = row.get('srv_n_prompt')
            cut = long and s is not None and (s < 0.97 * row['n_prompt'])
            emit(dict(row, scen=name, status='cached_prompt' if cut else 'ok'))
        except Exception as e:
            emit({'scen': name, 'status': 'error', 'err': repr(e)[:300]})
    q = '\n\nReply with one word.'
    cell('pp8k', lambda: chat(U(x['pp8k'] + q), 2), True)
    cell('pp32k', lambda: chat(U('Long reading %d: two chapters follow.\n\n' % r + y['d16k'] + '\n\n' + x['d16k'] + q), 2), True)
    z = TX[(r + 1) % len(TX)]
    cell('pp32k2', lambda: chat(U('Second long reading %d: two more chapters follow.\n\n' % r + z['d16k'] + '\n\n' + y['d16k'] + q), 2), True)
    ask = 'Write an original story of about 600 words about %s. Do not quote or summarise any text above.'
    cell('d0', lambda: chat(U(ask % x['story']), 256))
    cell('d0b', lambda: chat(U(ask % y['story']), 256))
    cell('d16k', lambda: chat(U('Reader %d.\n\n' % r + x['d16k'] + '\n\n' + ask % x['story']), 256), True)
    m = []
    for i, t in enumerate(['You are a helpful assistant. Explain, step by step, how a hash map handles collisions, compare open addressing with chaining, and give a short Python example.', 'Now make the example thread safe and explain the cost.', 'Summarize the trade-offs in five bullet points.']):
        m.append({'role': 'user', 'content': t})
        got = {}

        def turn():
            got.update(chat(m, 128))
            return dict(got, turn=i)
        cell('chat', turn)
        m.append({'role': 'assistant', 'content': got.get('text') or got.get('think') or 'ok'})
    cell('sampled', lambda: chat(U('Tell me about the history of clocks in about 200 words.'), 200, temperature=1.0, top_p=0.95, top_k=64, min_p=0.01, seed=7))

    def two():
        o = {}
        g = threading.Barrier(2)

        def one(k, s):
            g.wait()
            o[k] = chat(U(s), 200)
        th = [threading.Thread(target=one, args=(k, s)) for k, s in enumerate((x['copy'][:6000] + '\nExplain what this file does.', 'Explain how tides work, for a ten year old, in about 200 words.'))]
        [t.start() for t in th]
        [t.join() for t in th]
        if len(o) < 2:
            raise RuntimeError('one of two chats failed')
        w = max((v['t1'] for v in o.values())) - min((v['t0'] for v in o.values()))
        n = sum((v['n'] for v in o.values()))
        return {'n': n, 'wall': round(w, 3), 'dec': round(n / w, 2), 'text': o[0]['think'] + o[0]['text'] + '\n@@\n' + o[1]['think'] + o[1]['text']}
    cell('two', two)

    def js():
        v = chat(U('Invent a person who lives in Lisbon. Answer with the JSON object only.'), 400, response_format={'type': 'json_schema', 'json_schema': {'name': 'person', 'strict': True, 'schema': SCHEMA}}, **NOTHINK)
        try:
            o = json.loads(v['text'])
            v['valid'] = set(o) == set(SCHEMA['required']) and isinstance(o['age'], int) and (len(o['hobbies']) == 3)
        except Exception:
            v['valid'] = False
        return v
    cell('json', js)

    def tool():
        v = chat(U('What is the weather in Paris right now, in celsius? Use the tool.'), 400, tools=TOOL, **NOTHINK)
        try:
            v['valid'] = v['tools'][0]['name'] == 'get_weather' and json.loads(v['tools'][0]['arguments']) == {'city': 'Paris', 'unit': 'celsius'}
        except Exception:
            v['valid'] = False
        return v
    cell('tool', tool)
    if vision:

        def pic():
            v = chat([{'role': 'user', 'content': [{'type': 'text', 'text': 'Name the two shapes in this picture and their colours, one short sentence.'}, {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + png()}}]}], 80, **NOTHINK)
            t = v['text'].lower()
            v['valid'] = 'red' in t and 'blue' in t and ('circle' in t or 'disc' in t or 'disk' in t) and ('square' in t)
            return v
        cell('picture', pic)
TEXTS = ['Explain in five sentences why the sky is blue and sunsets are red.', 'Write a Python function that merges two sorted lists, then explain its complexity.', 'List the planets of the solar system with one fact each.']

def texts(emit):
    for i in range(4):
        t = TEXTS[i] if i < 3 else TX[0]['d16k'] + '\n\nIn one paragraph, what is the text above about?'
        try:
            pr = http('/apply-template', {'messages': U(t)})['prompt']
            ids = http('/tokenize', {'content': pr, 'add_special': True, 'parse_special': True})['tokens']
            j = http('/completion', {'prompt': ids, 'n_predict': 200, 'temperature': 0, 'seed': 1, 'cache_prompt': False, 'return_tokens': True, 'stream': False})
            emit({'scen': 'text%d' % i, 'status': 'ok', 'ids': ids if i < 3 else None, 'n_prompt': len(ids), 'gen': j.get('tokens'), 'text': j.get('content')})
        except Exception as e:
            emit({'scen': 'text%d' % i, 'status': 'error', 'err': repr(e)[:300]})

def ties(rows, emit, a='r142', b='rnew'):
    G = {(r['arm'], r['scen']): r for r in rows if r['round'] == 0 and r['scen'].startswith('text') and (r['status'] == 'ok')}
    for i in range(4):
        p, q = (G.get((a, 'text%d' % i)), G.get((b, 'text%d' % i)))
        if not p or not q or (not p['gen']) or (not q['gen']):
            continue
        k = next((k for k, (u, v) in enumerate(zip(p['gen'], q['gen'])) if u != v), None)
        if k is None:
            emit({'scen': 'tie', 'status': 'ok', 'text_no': i, 'same': True, 'with': b})
            continue
        try:
            ids = p['ids'] or http('/tokenize', {'content': http('/apply-template', {'messages': U(TX[0]['d16k'] + '\n\nIn one paragraph, what is the text above about?')})['prompt'], 'add_special': True, 'parse_special': True})['tokens']
            j = http('/completion', {'prompt': ids + p['gen'][:k], 'n_predict': 1, 'temperature': 0, 'n_probs': 20, 'cache_prompt': False, 'stream': False})
            t = {c['id']: c['logprob'] for c in j['completion_probabilities'][0].get('top_logprobs') or []}
            u, v = (p['gen'][k], q['gen'][k])
            emit({'scen': 'tie', 'status': 'ok', 'text_no': i, 'same': False, 'with': b, 'at': k, 'gap': None if u not in t or v not in t else round(t[u] - t[v], 4), 'rank': [sorted(t, key=t.get, reverse=True).index(z) if z in t else None for z in (u, v)]})
        except Exception as e:
            emit({'scen': 'tie', 'status': 'error', 'text_no': i, 'err': repr(e)[:300]})

def command(plan, arm):
    b = 'r142' if arm.startswith('r142') else 'rnew'
    s = P[plan][b]
    av = P[plan]['r142' if arm == 'rnewo' else b]['argv']
    env = dict(s['env'])
    for k in GROUP[int(arm.split('-')[1])] if '-' in arm else []:
        env.pop(k, None)
    if arm == 'rnewm':
        env.update(MMVQ)
    skip = {'--port', '--host', '--alias', '--slot-save-path', '--api-key-file', '--video-ffmpeg-dir'}
    o, i = ([], 0)
    while i < len(av):
        if av[i] in skip:
            i += 2
            continue
        o.append(av[i].replace('@F:mmproj', R + '/m/' + plan.split('@')[0] + '/mmproj').replace('@F:', R + '/m/'))
        i += 1
    return (b, [os.path.join(BIN[b], 'llama-server' + EXE)] + o + ['--host', '127.0.0.1', '--port', str(PORT)], env)

class Mem(threading.Thread):

    def __init__(s, pid):
        super().__init__(daemon=True)
        s.pid = pid
        s.vram = s.ram = None
        s.anon = 0
        s.stop = False
        s.p = None if FAKE or AMD or NOVRAM else subprocess.Popen(['nvidia-smi', '-i', '0', '--query-gpu=memory.free', '--format=csv,noheader,nounits', '-lms', '200'], stdout=subprocess.PIPE, text=True)
        if s.p:
            threading.Thread(target=s.smi, daemon=True).start()

    def smi(s):
        for l in s.p.stdout:
            if l.strip().isdigit():
                s.vram = min(s.vram or 1 << 30, int(l))

    def run(s):
        while not s.stop:
            try:
                s.ram = min(s.ram or 1 << 30, next((int(l.split()[1]) >> 10 for l in open('/proc/meminfo') if l.startswith('MemAvailable'))))
                s.anon = max(s.anon, next((int(l.split()[1]) >> 10 for l in open('/proc/%d/status' % s.pid) if l.startswith('RssAnon'))))
            except Exception:
                pass
            if AMD and (not NOVRAM):
                s.vram = min(s.vram or 1 << 30, smi_free())
            time.sleep(0.2 if AMD else 0.5)

def stop(p):
    try:
        p.terminate() if os.name == 'nt' else os.killpg(p.pid, signal.SIGTERM)
        p.wait(60)
    except Exception:
        try:
            p.kill() if os.name == 'nt' else os.killpg(p.pid, signal.SIGKILL)
            p.wait(30)
        except Exception:
            pass

def launch(plan, arm, r, d, rows, emit_file, ballast_free):
    b, cmd, env = command(plan, arm)
    lp = '%s/srv_%s_r%d.log' % (d, arm, r)
    t0 = time.time()

    def emit(row):
        row = dict(row, plan=plan, arm=arm, round=r)
        rows.append(row)
        emit_file.write(json.dumps(row) + '\n')
        emit_file.flush()
    e = {k: v for k, v in os.environ.items() if not re.match('(LLAMA_|GGML_|GGUF_)', k)}
    e.update(env)
    e['PATH' if os.name == 'nt' else 'LD_LIBRARY_PATH'] = BIN[b] + os.pathsep + e.get('PATH' if os.name == 'nt' else 'LD_LIBRARY_PATH', '')
    with open(lp, 'wb') as lf:
        p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=e, start_new_session=True, cwd=BIN[b])
        mem = Mem(p.pid)
        mem.start()
        up = False
        while time.time() - t0 < 900 and p.poll() is None:
            try:
                if http('/health', timeout=5).get('status') == 'ok':
                    up = True
                    break
            except Exception:
                time.sleep(0.5)
        load = round(time.time() - t0, 1)
        if up:
            try:
                if '--moe-cache-mib' in cmd:
                    http('/completion', {'prompt': WARM, 'n_predict': 1, 'temperature': 0, 'cache_prompt': False})
                chat(U('[case warmup]\nExplain how a hash table finds a value, including collisions and one small example.'), 128)
                chat(U(TX[(r + 1) % len(TX)]['pp8k']), 2)
            except Exception as x:
                emit({'scen': 'warm', 'status': 'error', 'err': repr(x)[:300]})
            cells(r, 'g26' in plan, emit)
            if r == 0:
                texts(emit)
            if r == 1 and arm in ('r142', 'rnew'):
                ties(rows, emit)
            if r == 1 and arm in ('r142', 'rnewo') and any((x['arm'] == 'rnewo' for x in rows)):
                ties(rows, emit, b='rnewo')
        died = p.poll()
        mem.stop = True
        if mem.p:
            mem.p.terminate()
        emit({'scen': 'server', 'status': 'ok' if up and died is None else 'crash' if up else 'no_server', 'rc': died, 'load_s': load, 'vram_free_min': mem.vram, 'ram_avail_min': mem.ram, 'anon_max': mem.anon, 'ballast_free': ballast_free, 'secs': round(time.time() - t0, 1)})
        stop(p)
    L = open(lp, encoding='utf-8', errors='replace').read()
    emit({'scen': 'log', 'status': 'ok', 'asserts': len(re.findall('GGML_ASSERT|GGML_ABORT|out of memory|failed to (?:decode|allocate)|Segmentation', L)), 'engaged': engaged(L)})
    time.sleep(2)
    log(plan, arm, 'round', r, 'load %.1f s, %.0f s in all, free VRAM min %s MiB, %s' % (load, time.time() - t0, mem.vram, 'died rc %s' % died if died is not None else 'ok' if up else 'NO SERVER'))
ENG = {}

def engaged(L):
    o = {k: len(re.findall(v, L)) for k, v in ENG.items()}
    o['notes'] = [x[-260:] for x in L.splitlines() if 'does not match' in x][:8]
    return o

def med(rows, arm, scen, key='dec'):
    v = [x[key] for x in rows if x['arm'] == arm and x['scen'] == scen and (x['status'] == 'ok') and x.get(key)]
    return st.median(v) if v else None
DEC, PRO = (('d0', 'd0b', 'd16k', 'chat', 'two', 'json', 'sampled'), ('pp8k', 'pp32k', 'pp32k2'))

def drafts(rows, new, again):
    A = {(x['arm'], x['round'], x['scen'], x.get('turn', 0)): x for x in rows if x['status'] == 'ok' and x.get('draft_acc') is not None and x.get('dec') and x.get('n') and (x['scen'] in ('d0', 'd0b', 'd16k', 'chat'))}
    k = [z[1:] for z in A if z[0] == 'r142' and (new,) + z[1:] in A]
    if not k:
        return None

    def tot(arms):
        X = [A[(a,) + z] for a in arms for z in k if (a,) + z in A]
        n = sum((x['n'] for x in X))
        c = sum((x['draft_acc'] for x in X))
        return (c / n, (n - c) / sum((x['n'] / x['dec'] for x in X)))
    u, v = (tot(['r142']), tot([new, again]))
    txt = lambda x: (x.get('think') or '') + (x.get('text') or '')
    return {'accepted': [round(u[0], 4), round(v[0], 4)], 'steps': round(v[1] / u[1], 4), 'same_text': round(sum((txt(A[('r142',) + z]) == txt(A[(new,) + z]) for z in k)) / len(k), 2)}

def verdict(plan, rows, new='rnew', again='rnewb'):
    o = {'plan': plan, 'cells': {}, 'fail': [], 'noisy': []}
    A = {x['arm'] for x in rows}
    C = {}
    for s in DEC + PRO:
        k = 'pp' if s in PRO else 'dec'
        v = {arm: [x[k] for x in rows if x['arm'] == arm and x['scen'] == s and (x['status'] == 'ok') and x.get(k)] for arm in A}
        judged = s not in ('json', 'sampled')
        if ONLY and s not in ONLY:
            continue
        if s == 'pp32k2' and (not any((x['scen'] == s for x in rows))):
            continue
        if not v['r142'] or not v[new]:
            if judged:
                o['fail'].append('%s: no value' % s)
            continue
        a, n, m = (st.median(v['r142']), st.median(v[new]), st.median(v[again]) if v.get(again) else None)
        q = st.median(v[new] + v.get(again, [])) / a
        turn = lambda w: [st.mean(w[z * len(w) // 2:(z + 1) * len(w) // 2]) for z in (0, 1)] if len(w) > 1 else [w[0]] * 2
        noise = max([abs(m / n - 1) if m else 0] + [abs(turn(v[z])[0] / turn(v[z])[1] - 1) / 2 for z in ('r142', new)])
        o['cells'][s] = {'r142': a, new: n, again: m, 'ratio': round(q, 4), 'noise': round(noise, 4), **({'rnewo': round(st.median(v['rnewo']) / a, 4)} if v.get('rnewo') else {})}
        if judged:
            C[s] = (q, noise, m / n if m else 1)
    lend = 'LLAMA_UNUSED' in P[plan][new]['env'] and (not nospeed(plan))
    if lend and 'pp32k' in C:
        w = {a: st.median([x['ttft'] for x in rows if x['arm'] in a and x['scen'] == 'pp32k' and (x['status'] == 'ok')]) for a in (('r142',), (new, again))}
        c = w[new, again] - w['r142',]
        o['growth'] = {'seconds': round(c, 2), 'ratio': round(C['pp32k'][0], 4)}
        if c > 1.5 or C['pp32k'][0] < 0.9 - C['pp32k'][1]:
            o['fail'].append('the growing 32K prompt costs %.2f s, %.3f of r14.2 (limit 1.5 s and 0.90)' % (c, C['pp32k'][0]))
        del C['pp32k']
        if 'pp32k2' in C and C['pp32k2'][0] < 0.97 - max(C['pp32k2'][1], 0.003):
            o['fail'].append('second 32K prompt %.3f of r14.2 (limit 0.97, noise %.3f)' % C['pp32k2'][:2])
    geo = lambda w: st.geometric_mean(w) if w else 0
    if nospeed(plan):
        o['speed_not_judged'] = {s: C[s][0] for s in C}
        C = {}
    for name, group, lim, one in (('decode', [s for s in DEC if s in C], 0.99, 0.96), ('prompt', [s for s in PRO if s in C], 0.97, 0.94)):
        if not group:
            continue
        q = geo([C[s][0] for s in group])
        nz = max(abs(geo([C[s][2] for s in group]) - 1), 0.003) if group else 0
        o[name] = {'ratio': round(q, 4), 'noise': round(nz, 4)}
        dr = drafts(rows, new, again) if name == 'decode' else None
        if dr:
            o['drafts'] = dr
        luck = dr and dr['same_text'] < 1 and (dr['steps'] >= lim - nz) and (dr['accepted'][1] >= 0.95 * dr['accepted'][0])
        if q < lim - nz and luck:
            o['noisy'].append('decode %.3f, but %.3f per step: other text, accepted drafts %.3f -> %.3f' % (q, dr['steps'], *dr['accepted']))
            C.update({s: (max(C[s][0], one), 0, 1) for s in group if C[s][0] >= one * 0.95})
        elif q < lim - nz:
            o['fail'].append('%s %.3f of r14.2 over all cells (limit %.2f, noise %.3f)' % (name, q, lim, nz))
        elif q < lim:
            o['noisy'].append('%s %.3f, inside the noise %.3f' % (name, q, nz))
        for s in group:
            if C[s][0] < one - C[s][1]:
                o['fail'].append('%s %.3f of r14.2 (one cell, limit %.2f, noise %.3f)' % (s, C[s][0], one, C[s][1]))
    for x in rows:
        if x['arm'] not in ('r142', new, again):
            continue
        if x['status'] in ('crash', 'no_server', 'error', 'cached_prompt'):
            o['fail'].append('%s r%d %s: %s %s' % (x['arm'], x['round'], x['scen'], x['status'], x.get('err', ''))[:200])
        if x.get('valid') is False:
            (o['fail'] if x['arm'] != 'r142' else o['noisy']).append('%s r%d %s: wrong answer' % (x['arm'], x['round'], x['scen']))
        if x['scen'] == 'log' and x['asserts']:
            o['fail'].append('%s r%d: %d assert / memory error lines' % (x['arm'], x['round'], x['asserts']))
    lo = {a: min([x['vram_free_min'] for x in rows if x['arm'] == a and x['scen'] == 'server' and x['vram_free_min']] or [0]) for a in ('r142', new, again)}
    o['vram_free_min'] = lo
    o['ram'] = {a: {'avail_min': min([x['ram_avail_min'] for x in rows if x['arm'] == a and x['scen'] == 'server' and x['ram_avail_min']] or [0]), 'private_max': max([x['anon_max'] for x in rows if x['arm'] == a and x['scen'] == 'server'] or [0])} for a in ('r142', new, again)}
    if lend:
        if min(lo[new], lo[again]) < 300:
            o['fail'].append('free VRAM %d MiB, a lending plan needs 300 (r14.2 %d)' % (min(lo[new], lo[again]), lo['r142']))
    elif min(lo[new], lo[again]) < lo['r142'] - 64:
        o['fail'].append('free VRAM %d MiB against %d MiB on r14.2' % (min(lo[new], lo[again]), lo['r142']))
    o['ties'] = [{k: x.get(k) for k in ('arm', 'with', 'text_no', 'same', 'at', 'gap', 'rank')} for x in rows if x['scen'] == 'tie' and x['status'] == 'ok']
    for x in o['ties']:
        if x['with'] != ('rnewo' if 'rnewo' in A else new) or x['arm'] != 'r142':
            continue
        if not x['same'] and (x['gap'] is None or x['gap'] > 0.25):
            o['fail'].append('text %d differs at token %s and r14.2 clearly prefers its own (gap %s)' % (x['text_no'], x['at'], x['gap']))
    g = lambda a, i: next((x['gen'] for x in rows if x['arm'] == a and x['round'] == 0 and (x['scen'] == 'text%d' % i) and (x['status'] == 'ok')), None)
    o['repeats_itself'] = [g(new, i) == g(again, i) for i in range(4)]
    s = P[plan]['rnew']['env']
    old = P[plan]['r142']['env']
    o['set'] = {k: v for k, v in s.items() if old.get(k) != v}
    o['engaged'] = {k: 'no proof line' if k not in ENG else sum((x['engaged'][k] for x in rows if x['scen'] == 'log' and x['arm'] in (new, again))) for k in o['set']}
    o['PASS'] = not o['fail']
    return o

def nospeed(plan):
    return 'slow' in plan or ':' in plan or os.environ.get('GATE_NOSPEED') == '1'

def vram_after_load(plan, arm, d):
    b, cmd, env = command(plan, arm)
    e = {k: v for k, v in os.environ.items() if not re.match('(LLAMA_|GGML_|GGUF_)', k)}
    e.update(env)
    e['PATH' if os.name == 'nt' else 'LD_LIBRARY_PATH'] = BIN[b] + os.pathsep + e.get('PATH' if os.name == 'nt' else 'LD_LIBRARY_PATH', '')
    v = None
    with open('%s/load_%s.log' % (d, arm), 'wb') as lf:
        p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=e, start_new_session=True, cwd=BIN[b])
        t0 = time.time()
        while time.time() - t0 < 900 and p.poll() is None and (v is None):
            try:
                if http('/health', timeout=5).get('status') == 'ok':
                    http('/completion', {'prompt': WARM, 'n_predict': 1, 'temperature': 0, 'cache_prompt': False})
                    v = None if FAKE else smi_free()
                    break
            except Exception:
                time.sleep(0.5)
        stop(p)
    return v
MMVQ = {}
MMVQ_ON = {}

def hold(plan, d):
    want = FREE.get((re.match('\\d+', plan.split('@')[1]) or [''])[0])
    if not want or FAKE:
        return None
    bl = d + '/ballast.log'
    bal = subprocess.Popen([sys.executable, '-u'] + ([os.environ['GATE_BALLAST'], str(want)] if AMD else [R + '/box/ballast.py', '--free-mib', str(want)]), stdout=open(bl, 'w'), stderr=subprocess.STDOUT)
    for _ in range(120):
        time.sleep(1)
        if re.search('READY', open(bl).read()) or bal.poll() is not None:
            break
    log(plan, 'ballast:', open(bl).read().strip()[-200:])
    if bal.poll() is not None or 'READY' not in open(bl).read():
        bal.kill()
        return False
    return bal

def main(model, only=None):
    for plan in [p for p in P if (p in only if only else p.split('@')[0] == model)]:
        d = OUT + '/' + plan.replace('@', '_').replace(':', '_ram')
        os.makedirs(d, exist_ok=True)
        rows = []
        f = open(d + '/rows.jsonl', 'w', encoding='utf-8')
        want = FREE.get((re.match('\\d+', plan.split('@')[1]) or [''])[0])
        bal = None
        free = None
        if want and (not FAKE):
            bl = d + '/ballast.log'
            bal = subprocess.Popen([sys.executable, '-u'] + ([os.environ['GATE_BALLAST'], str(want)] if AMD else [R + '/box/ballast.py', '--free-mib', str(want)]), stdout=open(bl, 'w'), stderr=subprocess.STDOUT)
            for _ in range(120):
                time.sleep(1)
                if re.search('READY', open(bl).read()) or bal.poll() is not None:
                    break
            log(plan, 'ballast:', open(bl).read().strip()[-200:])
            if bal.poll() is not None or 'READY' not in open(bl).read():
                bal.kill()
                json.dump({'plan': plan, 'PASS': False, 'fail': ['ballast failed']}, open(d + '/VERDICT.json', 'w'))
                log('VERDICT', plan, 'FAIL ballast failed')
                f.close()
                continue
        if not FAKE:
            free = smi_free()
        try:
            arms = ['r142', 'rnew', 'rnewb'] + (['rnewo'] if changed(plan) else [])
            log('PLAN', plan, 'arms', arms, 'free VRAM', free)
            T0 = time.time()
            for r in (0, 1):
                for a in arms if r == 0 else arms[::-1]:
                    if time.time() > HARD:
                        log('TIME', plan, a, 'round', r, 'not run: hard limit')
                        continue
                    launch(plan, a, r, d, rows, f, free)
            if not {'r142', 'rnew'} <= {x['arm'] for x in rows if x['status'] == 'ok'}:
                log('VERDICT', plan, 'NOT RUN, no time')
                json.dump({'plan': plan, 'PASS': False, 'fail': ['not run: no time']}, open(d + '/VERDICT.json', 'w'))
                continue
            v = verdict(plan, rows)
            if 'GGML_CUDA_MOE_REDUCE_INPLACE' in v['set']:
                n = next((i for i, g in enumerate(GROUP) if g[0] == 'GGML_CUDA_MOE_REDUCE_INPLACE'))
                on, off = (vram_after_load(plan, 'rnew', d), vram_after_load(plan, 'rnew-%d' % n, d))
                v['free_vram_after_load'] = {'GGML_CUDA_MOE_REDUCE_INPLACE on': on, 'off': off}
                v['engaged']['GGML_CUDA_MOE_REDUCE_INPLACE'] = 'free VRAM after load %s MiB on, %s MiB off' % (on, off)
                log(plan, 'MOE_REDUCE_INPLACE', v['engaged']['GGML_CUDA_MOE_REDUCE_INPLACE'])
            json.dump(v, open(d + '/VERDICT.json', 'w'), indent=1)
            log('VERDICT', plan, 'PASS' if v['PASS'] else 'FAIL', v['fail'][:6], 'noisy', v['noisy'][:4])
            one = (time.time() - T0) / (2 * len(arms))
            if not v['PASS']:
                gs = [i for i, g in enumerate(GROUP) if g[0] in v['set']]
                gs = gs if len(gs) > 1 or not gs else gs
                if time.time() + one * (len(gs) + 1) < T_END:
                    for a in ['rnew'] + ['rnew-%d' % i for i in gs]:
                        launch(plan, a, 2, d, rows, f, free)
                    res = {}
                    for i in gs:
                        res['+'.join(GROUP[i])] = {s: round((med([x for x in rows if x['round'] == 2], 'rnew-%d' % i, s, 'pp' if s in PRO else 'dec') or 0) / (med([x for x in rows if x['round'] == 2], 'rnew', s, 'pp' if s in PRO else 'dec') or 1), 4) for s in DEC + PRO}
                        res['+'.join(GROUP[i])]['errors'] = [x['scen'] + ' ' + x['status'] for x in rows if x['arm'] == 'rnew-%d' % i and x['status'] != 'ok']
                        res['+'.join(GROUP[i])]['vram_free_min'] = next((x['vram_free_min'] for x in rows if x['arm'] == 'rnew-%d' % i and x['scen'] == 'server'), None)
                    v['switch_off'] = res
                    json.dump(v, open(d + '/VERDICT.json', 'w'), indent=1)
                    log('SWITCH OFF', plan, json.dumps(res)[:900])
                else:
                    log(plan, 'no time left for the switch-off runs')
        finally:
            f.close()
            if bal:
                bal.terminate()
                bal.wait(30)
                time.sleep(2)

def changed(plan):
    n = lambda v: [x for i, x in enumerate(v) if x not in ('--port', '--slot-save-path', '--api-key-file', '--cache-ram') and (i == 0 or v[i - 1] not in ('--port', '--slot-save-path', '--api-key-file', '--cache-ram'))]
    return n(P[plan]['r142']['argv']) != n(P[plan]['rnew']['argv'])
if __name__ == '__main__':
    t = time.time()
    main(sys.argv[1], sys.argv[2].split(',') if len(sys.argv) > 2 else None)
    open(os.environ.get('LEAN_TIMED', '/dev/null'), 'a').write('%d\n' % (time.time() - t))
