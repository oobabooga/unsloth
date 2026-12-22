# SPDX-License-Identifier: AGPL-3.0-only
"""Server A/B for CPU kernel switches: rotated rounds, a fresh server per launch, greedy, text hash per cell.
e2e.py --bin DIR --model M --out DIR --arms base,aa,one --cells d0,chat --rounds 3 --argv "..." [--cpu 1]"""
import argparse, hashlib, json, os, re, signal, statistics as st, subprocess, sys, time, urllib.request
ARMS = {
    'base': {}, 'aa': {}, 'pool': {},  # pool: the other build (--bin2), with its own CPU pool
    'wide': {'GGML_CPU_MMID_LOCAL_WIDE': '1'}, 'one': {'GGML_CPU_MOE_ONE_PASS': '1'},
    'onepf': {'GGML_CPU_MOE_ONE_PASS': '1', 'GGML_CPU_MOE_ONE_PASS_PF': '2'}, 'rows': {'GGML_CPU_MMID_ROWS': '1'},
    'both': {'GGML_CPU_MMID_ROWS': '1', 'GGML_CPU_MOE_ONE_PASS': '1'}, 'prof': {'GGML_CPU_PROF': '1'},
    'profboth': {'GGML_CPU_PROF': '1', 'GGML_CPU_MMID_ROWS': '1', 'GGML_CPU_MOE_ONE_PASS': '1'},
}
p = argparse.ArgumentParser()
for k, d in dict(bin='', model='', out='', arms='base,aa', cells='d0,chat', argv='', rounds='3', cpu='0', bin2='', port='18555', trace='').items(): p.add_argument('--' + k, default=d)
a = p.parse_args(); os.makedirs(a.out, exist_ok=True)
FILL = 'The harbour master wrote every arrival in a green ledger, with the tide, the cargo and the weather. '
def post(path, body, t=1800):
    r = urllib.request.Request(f'http://127.0.0.1:{a.port}{path}', json.dumps(body).encode(), {'Content-Type': 'application/json'})
    return json.loads(urllib.request.urlopen(r, timeout=t).read())
def comp(prompt, n):
    return post('/completion', dict(prompt=prompt, n_predict=n, temperature=0, top_k=1, ignore_eos=True, cache_prompt=False, seed=1))
def throttled():
    try: return sum(int(l.split()[1]) for l in open('/sys/fs/cgroup/cpu.stat') if l.startswith('throttled_usec'))
    except Exception: return -1
def facts(log):
    t = open(log, errors='replace').read()
    nt = re.search(r'n_threads = (\d+)', t)
    ms = re.findall(r'ubatch\s*(<= \d+|> \d+): hits = (\d+), misses = (\d+) \((\d+) on the CPU\)', t)
    pool = re.findall(r'CPU expert pool: [^\n]*', t)
    return dict(n_threads=nt.group(1) if nt else None, misses=ms, pool=pool[-1:])
def run(arm, rnd):
    binp = a.bin2 if arm == 'pool' else a.bin
    env = dict(os.environ, **ARMS[arm.split('+')[0]])
    env['LD_LIBRARY_PATH'] = binp + ':' + env.get('LD_LIBRARY_PATH', '')
    if a.cpu == '1': env['CUDA_VISIBLE_DEVICES'] = ''
    if a.trace and arm != 'base': env[a.trace] = 'trace'
    log = open(f'{a.out}/srv_{arm}_r{rnd}.log', 'w')
    s = subprocess.Popen([binp + '/llama-server', '-m', a.model, '--host', '127.0.0.1', '--port', a.port] + a.argv.split(), env=env, stdout=log, stderr=log)
    out = []; th0 = throttled()
    try:
        t0 = time.time()
        while True:
            if s.poll() is not None: raise RuntimeError('server died rc=%s' % s.returncode)
            try:
                if json.loads(urllib.request.urlopen(f'http://127.0.0.1:{a.port}/health', timeout=2).read()).get('status') == 'ok': break
            except Exception: pass
            if time.time() - t0 > 900: raise RuntimeError('no start')
            time.sleep(1)
        comp(FILL * 40, 96)  # the first prompt after a start is discarded
        for cell in a.cells.split(','):
            if cell == 'd0': reqs = [('Write a long story about a lighthouse keeper who finds a map.', 256)] * 2
            elif cell == 'chat': reqs = [('Explain how a hash map handles collisions, with code.\n' + FILL * 8, 128), ('List ten uses of copper and the reason for each.\n' + FILL * 5, 128), ('Compare TCP and QUIC for a game server.\n' + FILL * 6, 128)]
            elif cell.startswith('pp'): reqs = [(f'{i} ' + FILL * (int(cell[2:]) // 21), 4) for i in range(3)]
            for i, (pr, n) in enumerate(reqs):
                r = comp(pr, n); t = r['timings']
                out.append(dict(arm=arm, round=rnd, cell=cell, i=i, pp=t['prompt_per_second'], tg=t['predicted_per_second'], pn=t['prompt_n'], hits=t.get('moe_cache_hits'), misses=t.get('moe_cache_misses'), sha=hashlib.sha256(r['content'].encode()).hexdigest()[:12]))
    finally:
        s.send_signal(signal.SIGINT)
        try: s.wait(60)
        except Exception: s.kill(); s.wait()
        log.close()
        lib = binp + '/libggml-cpu.so.1'
        print('FACTS', arm, rnd, dict(facts(log.name), throttled_ms=(throttled() - th0) // 1000, lib=hashlib.sha256(open(lib, 'rb').read()).hexdigest()[:12] if os.path.exists(lib) else 'static or variants'), flush=True)
    return out
arms = a.arms.split(','); rows = []
for r in range(int(a.rounds)):
    for i in range(len(arms)):
        arm = arms[(i + r) % len(arms)]
        try: got = run(arm, r)
        except Exception as e: got = [dict(arm=arm, round=r, err=repr(e))]
        rows += got
        with open(a.out + '/rows.jsonl', 'a') as f:
            for g in got: f.write(json.dumps(g) + '\n')
        print(arm, r, [(g.get('cell'), round(g.get('pp', 0)), round(g.get('tg', 0), 2), g.get('sha')) if 'err' not in g else g for g in got], flush=True)
for cell in a.cells.split(','):
    m = 'pp' if cell.startswith('pp') else 'tg'
    ref = {x['i']: x['sha'] for x in rows if x.get('arm') == 'base' and x.get('cell') == cell}
    base = None
    for arm in arms:
        v = [x[m] for x in rows if x.get('arm') == arm and x.get('cell') == cell]
        if not v: print('SUM', cell, arm, 'no data'); continue
        md = st.median(v); base = base or md
        same = sum(x['sha'] == ref.get(x['i']) for x in rows if x.get('arm') == arm and x.get('cell') == cell)
        print(f'SUM {cell} {m} {arm}: {md:.2f} [{min(v):.2f}-{max(v):.2f}] {100*(md/base-1):+.2f}% text same {same}/{len(v)}', flush=True)
