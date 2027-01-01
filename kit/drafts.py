import collections, json, math, os, statistics as st, subprocess, sys, time
K = ('short', 'chat', 'after 16K')
COPY = ('repeat', 'rewrite', 'code chat')
TT = (0, 0.7)
NOUN = 'order invoice parcel ticket booking sensor lesson recipe shipment meeting contract vehicle customer article payment station plant library member device'.split()
VERB = 'load check merge sort count export update archive filter group rename split'.split()

def code(i):
    n, m = (NOUN[i % len(NOUN)], NOUN[(7 * i + 3) % len(NOUN)])
    L = ['import json', 'import logging', '', 'LOG = logging.getLogger("%s_%d")' % (n, i), '']
    for j in range(6):
        v = VERB[(5 * i + 2 * j + i // 12) % len(VERB)]
        L += ['def %s_%s(%ss, %s_id, limit=%d):' % (v, n, n, m, 10 + 7 * i + j), '    """%s every %s that belongs to the %s."""' % (v.capitalize(), n, m), '    result = []', '    for %s in %ss:' % (n, n), '        if %s["%s_id"] != %s_id or len(result) >= limit:' % (n, m, m), '            continue', '        result.append({"id": %s["id"], "%s": %s_id, "step": %d})' % (n, m, m, 3 * i + j), '    LOG.info("%s: %%d %ss", len(result))' % (v, n), '    return result', '']
    return '```python\n' + '\n'.join(L) + '```'

def launch(b, name, f, i):
    c = [str(x) for x in b['cmd']]
    S = dict(f.get('set') or {})
    S.update({'--spec-draft-' + k.replace('_', '-'): f[k] for k in ('n_max', 'p_min') if k in f})
    for k, v in S.items():
        if v is None:
            if k in c:
                del c[c.index(k):c.index(k) + 2]
        elif k in c:
            c[c.index(k) + 1] = str(v)
        else:
            c += [k, str(v)]
    return dict(b, name=name, cmd=c, env={k: v for k, v in dict(b.get('env') or {}, **f.get('env') or {}).items() if v is not None})

def main(O, cfg):
    H = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, H)
    import qbench as q
    END = time.time() + 60 * float(os.environ.get('MAXMIN', '80'))
    os.makedirs(O, exist_ok=True)
    P = json.load(open(H + '/prompts.json', encoding='utf-8'))['rounds']
    rows = open(O + '/rows.jsonl', 'a', encoding='utf-8')
    bad = 0
    M = q.MANYP
    last = {}
    for blk in json.load(open(cfg)):
        A = {a['name']: a for a in json.load(open(H + '/' + blk['plan'], encoding='utf-8'))['arms']}
        m = blk['model']
        for r in range(blk['rounds']):
            names = [n for n, f in blk['arms'].items() if r < f.get('rounds', 99)]
            names = names if r % 2 == 0 else names[::-1]
            for name in names:
                pf = os.environ.get('PAUSE_FILE')
                t = time.time()
                while pf and os.path.exists(pf) and (time.time() - t < 900):
                    open(pf + 'D', 'w').close()
                    time.sleep(2)
                if pf and os.path.exists(pf + 'D'):
                    os.remove(pf + 'D')
                    END += time.time() - t
                if time.time() > END - 1.1 * last.get(m, 120):
                    print('no time for', m, name, r, flush=True)
                    continue
                arm = q.same_prompt(launch(A['U'], name, blk['arms'][name], r))
                port = arm['port']
                ex = arm.get('extra_body') or {}
                env = {k: v for k, v in os.environ.items() if 'TOKEN' not in k and 'API_KEY' not in k}
                env.update({k: str(v) for k, v in arm['env'].items()})
                if q.health(port, '/health'):
                    print('port busy, stopped', flush=True)
                    return 3
                if env.get('GGML_VK_KERNEL_CACHE_DIR'):
                    os.makedirs(env['GGML_VK_KERNEL_CACHE_DIR'], exist_ok=True)
                t = time.time()
                lf = open('%s/srv_%s_%s_r%d.log' % (O, m, name, r), 'w', encoding='utf-8')
                p = subprocess.Popen(arm['cmd'], stdout=lf, stderr=subprocess.STDOUT, env=env)
                ok = False
                while time.time() - t < 600 and p.poll() is None and (not ok):
                    ok = q.health(port, '/health')
                    time.sleep(0.5)
                print(time.strftime('%H:%M:%S'), m, name, r, 'ready' if ok else 'NO SERVER', '%.0f s' % (time.time() - t), flush=True)
                bad += not ok

                def one(k, T, no, msg, seed):
                    x, y = q.chat(port, msg, 384 if k in COPY else 128, dict(ex, temperature=T, top_p=0.95 if T else 1, seed=seed))
                    x.pop('chunk_ms', 0)
                    rows.write(json.dumps(dict(x, model=m, arm=name, base=blk['base'], round=r, T=T, kind=k, no=no)) + '\n')
                    rows.flush()
                    return y
                try:
                    if ok:
                        q.warmups(arm, port, ex, lf)
                        q.chat(port, [{'role': 'user', 'content': P[3]['pp8k'] + '\n\nReply with one word.'}], 2, ex)
                        for k, t8 in (('prompt 8K', P[1]['pp8k']), ('prompt 32K', P[0]['d16k'] + '\n\n' + P[1]['d16k'])) if blk.get('prompts') else ():
                            x = q.chat(port, [{'role': 'user', 'content': t8 + '\n\nReply with one word.'}], 2, dict(ex, temperature=0))[0]
                            rows.write(json.dumps(dict({z: x.get(z) for z in ('n_prompt', 'ttft')}, model=m, arm=name, base=blk['base'], round=r, T=0, kind=k)) + '\n')
                            rows.flush()
                        for T, ns, nc in ((0, 6, 1), (0.7, 10, 2))[:1 if blk.get('t0') else 2]:
                            for i in range(ns):
                                one('short', T, i, [{'role': 'user', 'content': 'Write about ' + M[(i + (6 + 10 * r if T else 0)) % len(M)] + ', in about 400 words.'}], 1000 * r + i)
                            for i in range(nc):
                                h = []
                                for z, a in enumerate(('Explain %s to a beginner.', 'Give a longer example.', 'What do people often get wrong about it?')):
                                    h.append({'role': 'user', 'content': a % M[(20 + i + (3 + 2 * r if T else 0)) % len(M)] if '%s' in a else a})
                                    y = one('chat', T, 10 * i + z, h, 2000 + 1000 * r + 10 * i + z)
                                    h.append(y if isinstance(y, dict) else {'role': 'assistant', 'content': str(y)})
                        for d in range(2):
                            for i, T in enumerate((0, 0) if blk.get('t0') else (0, 0.7, 0.7)):
                                one('after 16K', T, 10 * d + i, [{'role': 'user', 'content': P[d]['d16k'] + '\n\nLeave the text above alone. Explain in about 400 words ' + M[(30 + 3 * d + i + (6 * r + 6 if T else 0)) % len(M)] + '.'}], 3000 + 1000 * r + 10 * d + i)
                        for T in TT[:1 if blk.get('t0') else 2] if r < blk.get('copy', 0) else ():
                            for i in range(2):
                                z = i + (2 + 2 * r if T else 0)
                                one('repeat', T, i, [{'role': 'user', 'content': code(z) + '\n\nRepeat this file word for word. Reply with the code only.'}], 4000 + z)
                                one('rewrite', T, i, [{'role': 'user', 'content': code(z + 40) + '\n\nRename the parameter `limit` to `max_items` everywhere, add type hints to every function and reply with the whole file, code only.'}], 4100 + z)
                            h = []
                            z = 80 + (1 + r if T else 0)
                            for u, a in enumerate((code(z) + '\n\nAdd a docstring line that names the return value to every function. Reply with the whole file.', 'Now skip entries whose id is None in every function. Reply with the whole file.', 'Turn the functions into methods of one class. Reply with the whole file.')):
                                h.append({'role': 'user', 'content': a})
                                y = one('code chat', T, u, h, 4200 + 10 * z + u)
                                h.append(y if isinstance(y, dict) else {'role': 'assistant', 'content': str(y)})
                except Exception as e:
                    print('ERROR', m, name, r, type(e).__name__, flush=True)
                    lf.write(repr(e))
                    bad += 1
                p.terminate()
                try:
                    p.wait(40)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait(40)
                lf.close()
                last[m] = max(last.get(m, 0), time.time() - t)
                time.sleep(3)
    print('DRAFTS DONE, failed:', bad, flush=True)
    return int(bad > 0)

def show(f):
    R = [json.loads(l) for l in open(f, encoding='utf-8')]
    gm = lambda v: math.exp(st.mean(map(math.log, v)))
    for m in dict.fromkeys((r['model'] for r in R)):
        Y = [r for r in R if r['model'] == m and r['kind'][:6] == 'prompt']
        X = [r for r in R if r['model'] == m and r['kind'][:6] != 'prompt']
        b = X[0]['base']
        KK = K + tuple((k for k in COPY if any((r['kind'] == k for r in X))))
        A = list(dict.fromkeys((r['arm'] for r in X)))
        V, Q = ({}, {})
        print('\n%s, base %s\n| arm | text, temperature | replies (void) | tokens/s | to the base, per round | drafted / accepted per step | ms per step |\n|---|---|---|---|---|---|---|' % (m, b))
        ok = lambda r: r['n'] >= 60 and r.get('dec')
        ms = lambda g: sum((1000 * (r['n'] - 1) / r['dec'] for r in g))
        tk = lambda g: sum((r['n'] - 1 for r in g))
        for a in A:
            for c in [(k, T) for T in TT for k in KK]:
                v = [r for r in X if r['arm'] == a and (r['kind'], r['T']) == c]
                g = [r for r in v if ok(r)]
                if not v:
                    continue
                if not g:
                    print('| %s | %s, %s | 0 (%d) | void | | | |' % (a, *c, len(v)))
                    continue
                k = lambda n: sum((r.get(n) or 0 for r in g))
                s = tk(g) - k('draft_acc')
                q = []
                V[a, c] = 1000 * tk(g) / ms(g)
                for z in sorted({r['round'] for r in g}):
                    x, y = ([r for r in g if r['round'] == z], [r for r in X if r['arm'] == b and r['round'] == z and ((r['kind'], r['T']) == c) and ok(r)])
                    if y:
                        q.append(tk(x) / ms(x) / (tk(y) / ms(y)))
                if q:
                    Q[a, c] = gm(q)
                print('| %s | %s, %s | %d (%d) | %.1f | %s | %.2f / %.2f | %.2f |' % (a, *c, len(g), len(v) - len(g), V[a, c], ' '.join(('%.3f' % x for x in q)), k('draft_n') / s, k('draft_acc') / s, ms(g) / s))
        for a in A if Y else ():
            print('prompts, %s:' % a, '; '.join(('%s %s tokens/s, %.3f of %s' % (k, ' '.join(('%.0f' % (r['n_prompt'] / r['ttft']) for r in Y if r['arm'] == a and r['kind'] == k)), st.median([r['n_prompt'] / r['ttft'] for r in Y if r['arm'] == a and r['kind'] == k]) / st.median([r['n_prompt'] / r['ttft'] for r in Y if r['arm'] == b and r['kind'] == k]), b) for k in dict.fromkeys((r['kind'] for r in Y)))))
        w = {(r['arm'], r['round'], r['kind'], r['no']): r['sha'] for r in X if r['T'] == 0}
        for a in A:
            z = {T: [Q[a, (k, T)] for k in K if (a, (k, T)) in Q] for T in TT}
            cp = [Q[a, (k, T)] for k in KK[3:] for T in TT if (a, (k, T)) in Q]
            if a != b and len(z[0]) == 3 and (not z[0.7]):
                print('%s against %s: temperature 0 %.3f, lowest cell %.3f (first look)' % (a, b, gm(z[0]), min(z[0] + cp)))
            if a != b and all((len(z[T]) == 3 for T in TT)):
                e = [w[x] == w[(b, 0) + x[2:]] for x in w if x[0] == a and (b, 0) + x[2:] in w]
                print('%s against %s: temperature 0 %.3f, 0.7 %.3f, lowest cell %.3f; same words at 0: %d of %d -> %s' % (a, b, gm(z[0]), gm(z[0.7]), min(z[0] + z[0.7] + cp), sum(e), len(e), 'speed PASS' if min(gm(z[0]), gm(z[0.7])) >= 1.03 and min(z[0] + z[0.7] + cp) >= 0.99 else 'speed no'))
        for a in A:
            e = [w[x] == w[(a, 0) + x[2:]] for x in w if x[0] == a and x[1] and ((a, 0) + x[2:] in w)]
            print('%s repeats its own words at 0: %d of %d' % (a, sum(e), len(e)))
if __name__ == '__main__':
    sys.exit(show(sys.argv[2]) if sys.argv[1] == 'show' else main(*sys.argv[1:3]))
