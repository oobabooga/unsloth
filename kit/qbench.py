import hashlib, json, os, random, signal, subprocess, sys, threading, time, urllib.request
HERE = os.path.dirname(os.path.abspath(__file__))
STORY = ['a lighthouse keeper who finds a map in a bottle', 'a chess club in a small mountain town', 'an engineer who restores old clocks', 'a botanist cataloguing plants on a remote island', 'two rival bakers preparing for a festival', 'a cartographer lost in a desert']
DEPTHS = {'d0': 0, 'd3k5': 3500, 'd16k': 16000, 'd32k': 32000, 'd64k': 64000}
PP = {'pp512': 512, 'pp8k': 8192, 'pp8kw': 8192, 'pp12k': 12288, 'pp16k': 16384, 'pp32k': 32768, 'pp64k': 65536, 'pp60k': 60000}
QUALP = ['What is the capital of Australia? Answer in one sentence.', 'Compute 17 * 23 and show the arithmetic in two short steps.', 'Write a Python function is_prime(n) with a docstring.', 'Translate to French: The library opens at nine and closes at five.', 'List three differences between TCP and UDP as short bullet points.']
QUAL10 = QUALP + ['Explain in three sentences why the sky is blue.', 'Write a haiku about a river in winter.', 'A train leaves at 14:35 and arrives at 17:10. How long is the trip? Show the steps.', 'Give a JSON object with keys name, age and city for a fictional person.', 'What is the derivative of x^3 * sin(x)? Show the product rule step.']
QUAL_N = int(os.environ.get('QB_QUAL_N', '320'))
NDEC = int(os.environ.get('QB_NDEC', '256'))

def words(seed, n_tok):
    rnd = random.Random(seed)
    vocab = 'def class return import self value index buffer tensor layer expert cache prompt token decode result config device memory stream kernel batch offset length update check error state queue thread worker file path read write open close parse format string number list dict append extend sort filter map'.split()
    out, chars, i, target = ([], 0, 0, int(n_tok * 3.1))
    while chars < target:
        i += 1
        f = '_'.join((rnd.choice(vocab) for _ in range(2)))
        line = '    def %s_%d(self, %s, %s):\n        return self.%s(%s) + %d\n' % (f, i, rnd.choice(vocab), rnd.choice(vocab), rnd.choice(vocab), rnd.choice(vocab), rnd.randint(0, 9999))
        out.append(line)
        chars += len(line)
    return ''.join(out)

def amd_free():
    import glob as _g
    v = []
    for d in _g.glob('/sys/class/drm/card*/device'):
        try:
            v.append((int(open(d + '/mem_info_vram_total').read()) - int(open(d + '/mem_info_vram_used').read())) // 1048576)
        except Exception:
            pass
    return max(v) if v else None

def amd_gpu():
    import glob as _g
    used, busy = (0, 0)
    for d in _g.glob('/sys/class/drm/card*/device'):
        try:
            used += int(open(d + '/mem_info_vram_used').read()) // 1048576
            busy = max(busy, int(open(d + '/gpu_busy_percent').read()))
        except Exception:
            pass
    return (max(0, used - int(os.environ.get('QB_VRAM_BASE', '0'))), busy)

def http(url, body=None, timeout=60):
    req = urllib.request.Request(url, data=json.dumps(body).encode() if body is not None else None, headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode('utf-8', 'replace'))

def prep(url, out):
    wiki = open(os.path.join(HERE, 'wiki_full.txt')).read()

    def ntok(s):
        return len(http(url + '/tokenize', {'content': s})['tokens'])

    def cut(start, n):
        lo, hi = (n * 2, n * 6)
        while ntok(wiki[start:start + hi]) < n:
            hi *= 2
        while hi - lo > 16:
            mid = (lo + hi) // 2
            if ntok(wiki[start:start + mid]) < n:
                lo = mid
            else:
                hi = mid
        return wiki[start:start + hi]
    P = {'rounds': []}
    for r in range(6):
        rnd = random.Random(1000 + r)
        R = {}
        for k, n in list(PP.items()) + [(k, v) for k, v in DEPTHS.items() if v]:
            st = rnd.randrange(0, len(wiki) - n * 7)
            R[k] = cut(st, n)
            print('round', r, k, n, len(R[k]), flush=True)
        R['story'] = STORY[r % len(STORY)]
        R['copy'] = words(500 + r, 3500)
        R['chat_seed'] = 11 + r
        R['agent_seed'] = 21 + 10 * r
        P['rounds'].append(R)
    json.dump(P, open(out, 'w'))

class Sampler(threading.Thread):

    def __init__(self, pid):
        super().__init__(daemon=True)
        self.pid = pid
        self.stop = False
        self.vram = 0
        self.rss = 0
        self.free = None

    def run(self):
        while not self.stop:
            try:
                o = [amd_gpu()[0]]
                if o:
                    self.vram = max(self.vram, int(o[0]))
                    f = amd_free()
                    if f is not None:
                        self.free = f if self.free is None else min(self.free, f)
                tot = 0
                for p in os.listdir('/proc'):
                    if p.isdigit():
                        try:
                            if os.getpgid(int(p)) == self.pid:
                                for ln in open('/proc/%s/status' % p):
                                    if ln.startswith('VmRSS:'):
                                        tot += int(ln.split()[1]) // 1024
                        except Exception:
                            pass
                self.rss = max(self.rss, tot)
            except Exception:
                pass
            time.sleep(1.0)

def _chat(port, messages, max_tokens, extra):
    body = {'messages': messages, 'max_tokens': max_tokens, 'temperature': 0, 'top_p': 1, 'seed': 1, 'stream': True, 'stream_options': {'include_usage': True}}
    body.update(extra or {})
    req = urllib.request.Request('http://127.0.0.1:%d/v1/chat/completions' % port, data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
    ct = []
    t0 = time.time()
    t_first = None
    t_last = None
    chunks = 0
    text = []
    usage = None
    timings = None
    m0 = time.monotonic_ns()
    m_first = None
    m_last = None
    with urllib.request.urlopen(req, timeout=3600) as r:
        for raw in r:
            ln = raw.decode('utf-8', 'replace').strip()
            if not ln.startswith('data:'):
                continue
            d = ln[5:].strip()
            if d == '[DONE]':
                break
            try:
                j = json.loads(d)
            except Exception:
                continue
            if j.get('usage'):
                usage = j['usage']
            if j.get('timings'):
                timings = j['timings']
            for c in j.get('choices') or []:
                de = c.get('delta') or {}
                s = (de.get('content') or '') + (de.get('reasoning_content') or '')
                if s:
                    now = time.time()
                    mn = time.monotonic_ns()
                    if t_first is None:
                        t_first = now
                        m_first = mn
                    t_last = now
                    m_last = mn
                    chunks += 1
                    text.append(s)
                    ct.append(round(1000 * (now - t0), 2))
    t_end = time.time()
    txt = ''.join(text)
    n = (usage or {}).get('completion_tokens') or chunks
    npr = (usage or {}).get('prompt_tokens')
    hit = ((usage or {}).get('prompt_tokens_details') or {}).get('cached_tokens')
    ttft = (t_first or t_end) - t0
    dec = (n - 1) / max(1e-06, (t_last or t_end) - t_first) if t_first and n > 1 and t_last and (t_last > t_first) else None
    row = {'ttft': round(ttft, 4), 'n': n, 'chunks': chunks, 'n_prompt': npr, 'dec': round(dec, 2) if dec else None, 'pp': round(npr / ttft, 1) if npr and ttft > 0 else None, 'wall': round(t_end - t0, 3), 'sha': hashlib.sha1(txt.encode()).hexdigest()[:8], 'head': txt[:80], 'text': txt}
    if hit is not None:
        row['cached'] = hit
    if os.environ.get('QB_CT'):
        row['chunk_ms'] = ct
    row['t'] = [round(x, 2) for x in (t0, t_first or t_end, t_last or t_end)]
    row['mono'] = [m0, m_first, m_last, time.monotonic_ns()]
    if timings:
        row['tim'] = {k: v for k, v in timings.items() if isinstance(v, (int, float))}
    if timings:
        row['srv_pp'] = timings.get('prompt_per_second')
        row['srv_dec'] = timings.get('predicted_per_second')
        row['srv_n_prompt'] = timings.get('prompt_n')
        row['srv_n'] = timings.get('predicted_n')
        if 'draft_n' in timings:
            row['draft_n'] = timings.get('draft_n')
            row['draft_acc'] = timings.get('draft_n_accepted')
    return (row, txt)
LONG = ('pp512', 'pp12k', 'pp16k', 'pp8k', 'pp8kw', 'pp32k', 'pp60k', 'pp64k', 'd3k5', 'd16k', 'd64k')

def cg_stat():
    for p, u in (('/sys/fs/cgroup/cpu.stat', 1.0), ('/sys/fs/cgroup/cpu/cpu.stat', 0.001)):
        try:
            with open(p) as f:
                s = dict((l.split() for l in f))
            return {'cg_s': float(s.get('usage_usec', 0)) / 1000000.0, 'thr_n': float(s.get('nr_throttled', 0)), 'thr_ms': float(s.get('throttled_usec', s.get('throttled_time', 0))) * u / 1000}
        except (OSError, ValueError):
            continue
    return {}

def io_stat():
    d = {}
    try:
        d['rd_mb'] = max([0.0] + [float(x[7:]) / 1000000.0 for l in open('/sys/fs/cgroup/io.stat') for x in l.split() if x.startswith('rbytes=')])
    except (OSError, ValueError):
        pass
    try:
        s = dict((l.split() for l in open('/sys/fs/cgroup/memory.stat')))
        d.update(majflt=float(s['pgmajfault']), refault_mb=float(s['workingset_refault_file']) * 4096 / 1000000.0)
    except (OSError, ValueError, KeyError):
        pass
    return d

def ram_free_mb():
    try:
        a = [int(l.split()[1]) / 1024 for l in open('/proc/meminfo') if l.startswith('MemAvailable')][0]
        m = open('/sys/fs/cgroup/memory.max').read().strip()
        if m.isdigit():
            s = dict((l.split() for l in open('/sys/fs/cgroup/memory.stat')))
            a = min(a, (int(m) - int(s['anon']) - int(s.get('shmem', 0))) / 2 ** 20)
        return round(a)
    except (OSError, ValueError, KeyError, IndexError):
        return None

def chat(*a, **k):
    x = dict(cg_stat(), **io_stat())
    row, msg = _chat(*a, **k)
    y = dict(cg_stat(), **io_stat())
    row['ram_free_mb'] = ram_free_mb()
    row.update({n: round(y[n] - x[n], 2) for n in x if n in y})
    return (row, msg)

def cached(name, row):
    n, s = (row.get('n_prompt'), row.get('srv_n_prompt'))
    if name in LONG and n and ((row.get('cached') or 0) > 0.03 * n):
        return row['cached']
    return n - s if name in LONG and n and (s is not None) and (s < 0.97 * n) else None
MANYP = ['how a heat pump works', 'the causes of the French Revolution', 'a Python function that merges two sorted lists, with tests', 'a short story about a lighthouse keeper', 'the difference between TCP and UDP', 'a recipe for lentil soup', 'how vaccines train the immune system', 'a SQL query for the top 3 customers per month', 'the rules of chess for a beginner', 'why the sky is blue', 'a cover letter for a gardener', 'how to change a bicycle tyre', 'the plot of Hamlet in simple words', 'a C program that reverses a linked list', 'the water cycle', 'how interest rates affect house prices', 'a travel plan for three days in Lisbon', 'the proof that the square root of 2 is irrational', 'a poem about winter rain', 'how a compiler turns code into machine code', 'the main ideas of stoicism', 'a JavaScript debounce function with comments', 'the life of Marie Curie', 'how to train for a first marathon', 'the difference between RNA and DNA', 'a bash script that finds duplicate files', 'how sourdough bread rises', 'the history of the bicycle', 'a dialogue between a teacher and a curious pupil about gravity', 'how a transformer language model works', 'the pros and cons of remote work', 'a Rust struct for a bank account with methods', 'how volcanoes form', 'a product description for a wooden chair', 'the basics of music harmony', 'how public key cryptography works', 'an explanation of inflation for a child', 'a regular expression for dates, step by step', 'the migration of the Arctic tern', 'how to write a clear email to a busy manager', 'the design of a small vegetable garden', 'a Go program that serves files over HTTP', 'how the human eye sees colour', 'the story of the Suez Canal', 'a study plan for learning Spanish', 'how noise cancelling headphones work', 'a unit test for a stack class in Java', 'the ethics of self-driving cars', 'how a lock on a canal works', 'the causes of the First World War', 'a Python class for a deck of cards, with tests', 'a short scene in a crowded lift', 'the difference between HTTP and FTP', 'a recipe for apple pie', 'how a battery stores energy', 'a SQL query that finds missing invoices', 'the rules of tennis for a beginner', 'why leaves turn red in autumn', 'a complaint letter about a late parcel', 'how to paint a window frame', 'the plot of Don Quixote in simple words', 'a C function that counts words in a file', 'the carbon cycle', 'how exchange rates affect holidays', 'a travel plan for two days in Prague', 'the proof that there are infinitely many primes', 'a poem about an old harbour', 'how a database index speeds up a search', 'the main ideas of utilitarianism', 'a JavaScript countdown timer with comments', 'the life of Ada Lovelace', 'how to prepare for a job interview', 'the difference between a virus and a bacterium', 'a bash script that renames photos by date', 'how cheese is made', 'the history of the umbrella', 'a dialogue between a baker and a tax inspector', 'how a search engine ranks pages', 'the pros and cons of living on a boat', 'a Rust function that parses a temperature', 'how earthquakes are measured', 'a product description for a woollen scarf', 'the basics of black and white photography', 'how a zip file gets smaller', 'an explanation of taxes for a child', 'a regular expression for phone numbers, step by step', 'the life of the honey bee', 'how to give a short speech at a wedding', "the design of a children's playground", 'a Go program that counts lines of code', 'how the human ear hears a chord', 'the story of the Panama Canal', 'a study plan for learning the piano', 'how a refrigerator stays cold', 'a unit test for a queue class in Java', 'the ethics of zoos']
ASKS_V = 2
ASKS = {'d0': ['Write an original story of about 600 words about {}.', ['a young baker who enters a bread contest', 'a retired pilot who builds a small boat', 'a night nurse who finds a stray dog', 'a village postman who loses his bicycle', 'a tired painter who moves to an island', 'a quiet tailor who sews a flag']], 'd3k5': ['Leave the text above alone and write a diary entry of some 500 words by {}.', ['a sailor on his first long voyage', 'a teacher on her last school day', 'a miner on a cold winter morning', 'a student in a noisy new city', 'a nurse on a quiet Sunday night', 'a farmer during a very dry summer']], 'd16k': ['Ignore what stands above. Compose a long letter, roughly 600 words, in which {}.', ['a captain asks his brother for a loan', 'a widow thanks the doctor of her town', 'a farmer complains to the mayor about noise', 'a sailor tells his mother about a storm', 'a grandfather explains his garden to a child', 'a baker offers his shop to a cousin']], 'd64k': ['None of that matters now. Draft a radio play of around 600 words set in {}.', ['a small airport during heavy fog', 'an empty theatre after the show', 'a mountain hut during a storm', 'a quiet museum late at night', 'a narrow lift stuck between floors', 'a fishing boat at first light']], 'chat1': ['Explain step by step how {}, and add one small worked example.', ['a bank works out compound interest', 'a baker scales a bread recipe', 'a doctor reads a blood test', 'a tailor measures a new suit', 'a farmer plans his crop rotation', 'a builder checks a wall for damp']], 'chat2': ['Thanks. Now something else: compare {} and say which one you would choose.', ['wooden and metal garden fences', 'cotton and wool winter blankets', 'gas and electric kitchen stoves', 'trains and buses for daily travel', 'glass and plastic water bottles', 'gravel and concrete garden paths']], 'chat3': ['Good. A last and quite different question: give me five practical tips for {}.', ['keeping bees in a small town', 'learning to swim as an adult', 'packing a bag for cold weather', 'drawing faces with a soft pencil', 'saving water in an old house', 'speaking in front of a crowd']]}

def ask(cell, R):
    if os.environ.get('QB_ASK16') == 'story' and cell in ('d16k', 'd32k'):
        return 'Ignore what stands above. Write an original story of about 600 words about {}.'.format(['a shy clockmaker who repairs a tower', 'a young diver who finds an old ring', 'a gardener who grows a blue rose', 'a cook who opens a tiny inn', 'a boy who builds a kite', 'a singer who loses her hat'][R['_r']])
    t, x = ASKS[{'d32k': 'd16k'}.get(cell, cell)]
    return t.format(x[R['_r']])

def long_prompt(P, i):
    n = len(P['rounds'])
    t = '\n\n'.join((P['rounds'][(i + k) % n]['d16k'] for k in (2, 3, 0, 1)))
    return 'Long reading test, copy number %d of this evening. The stories below are printed four times, one after another.\n\n' % (i + 41) + t[:int(len(t) * 0.92)]
NOUN = 'order invoice parcel ticket booking sensor lesson recipe shipment meeting contract vehicle customer article payment station plant library member device'.split()
VERB = 'load check merge sort count export update archive filter group rename split'.split()

def code(i):
    n, m = (NOUN[i % len(NOUN)], NOUN[(7 * i + 3) % len(NOUN)])
    L = ['import json', 'import logging', '', 'LOG = logging.getLogger("%s_%d")' % (n, i), '']
    for j in range(6):
        v = VERB[(5 * i + 2 * j + i // 12) % len(VERB)]
        L += ['def %s_%s(%ss, %s_id, limit=%d):' % (v, n, n, m, 10 + 7 * i + j), '    """%s every %s that belongs to the %s."""' % (v.capitalize(), n, m), '    result = []', '    for %s in %ss:' % (n, n), '        if %s["%s_id"] != %s_id or len(result) >= limit:' % (n, m, m), '            continue', '        result.append({"id": %s["id"], "%s": %s_id, "step": %d})' % (n, m, m, 3 * i + j), '    LOG.info("%s: %%d %ss", len(result))' % (v, n), '    return result', '']
    return '```python\n' + '\n'.join(L) + '```'

def picture(w=1024, h=768, seed=9):
    import base64, struct, zlib
    ch = lambda t, d: struct.pack('>I', len(d)) + t + d + struct.pack('>I', zlib.crc32(t + d))
    px = b''.join((b'\x00' + bytes((v for x in range(w) for v in (x // 4 % 256, y // 3 % 256, 200 * ((x // 40 + y // 40) % 2)))) for y in range(h)))
    px = b'\x00' + bytes([40 * seed % 256]) * (3 * w) + px[3 * w + 1:]
    return [{'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + base64.b64encode(b'\x89PNG\r\n\x1a\n' + ch(b'IHDR', struct.pack('>IIBBBBB', w, h, 8, 2, 0, 0, 0)) + ch(b'IDAT', zlib.compress(px)) + ch(b'IEND', b'')).decode()}}, {'type': 'text', 'text': 'Describe the picture in one sentence.'}]

def scenario(port, name, R, extra):
    rows = []
    if name in ('lp', 'lp16k'):
        body = {'prompt': R['_lp'] if name == 'lp' else R['_lp16k'], 'temperature': 0, 'n_predict': 64, 'n_probs': 20, 'post_sampling_probs': False, 'cache_prompt': False, 'seed': 1, 'stream': False}
        t0 = time.time()
        j = http('http://127.0.0.1:%d/completion' % port, body, timeout=3600)
        wall = time.time() - t0
        toks = []
        for c in j.get('completion_probabilities') or []:
            toks.append([c.get('id'), [[t.get('id'), t.get('logprob')] for t in c.get('top_logprobs') or []]])
        txt = j.get('content') or ''
        tm = j.get('timings') or {}
        rows.append({'turn': 0, 'ttft': None, 'wall': round(wall, 3), 'n': len(toks), 'n_prompt': tm.get('prompt_n') or j.get('tokens_evaluated'), 'srv_pp': tm.get('prompt_per_second'), 'sha': hashlib.sha1(txt.encode()).hexdigest()[:8], 'head': txt[:80], 'text': txt, 'lp': toks})
        return rows
    if name == 'fill':
        base = 'http://127.0.0.1:%d' % port
        nc = json.load(urllib.request.urlopen(base + '/props', timeout=30))['default_generation_settings']['n_ctx']
        one = R['d16k']
        k = len(http(base + '/tokenize', {'content': one})['tokens'])
        want = nc - 1300
        parts = []
        while want > 0:
            f = min(1.0, want / k)
            parts.append('Part %d.\n' % len(parts) + one[:int(len(one) * f)])
            want -= int(k * f) + 8
        row, _ = chat(port, [{'role': 'user', 'content': '\n\n'.join(parts) + '\n\nReply with one word.'}], 2, extra)
        row.update(turn=0, n_ctx=nc)
        rows.append(row)
    elif name in ('two', 'four', 'four1k', 'four8k', 'turn400', 'turn32k'):
        import concurrent.futures as cf
        q = [ask('d0', dict(R, _r=k)) for k in range(2 if name == 'two' else 4)]
        if name not in ('two', 'four', 'four1k'):
            q = ['Copy %d of this reading, shifted.\n\n' % k + R['pp8k'][k * 300:] + '\n\nWrite a long summary of the text above.' for k in range(4 if name == 'four8k' else 1)]
        if name == 'turn32k':
            q = ['Copy 9 of this reading, shifted.\n\n' + R['pp32k'][900:] + '\n\nWrite a long summary of the text above.']
        t0 = time.time()
        N = {'two': 256, 'four': 256, 'four1k': 1024}.get(name, 400)
        with cf.ThreadPoolExecutor(4) as e:
            r4 = [x[0] for x in e.map(lambda x: chat(port, [{'role': 'user', 'content': x}], N, dict(extra, ignore_eos=True) if name in ('turn400', 'turn32k') else extra), q)]
        w = time.time() - t0
        row = {'turn': 0, 'wall': round(w, 3), 'n': sum((x['n'] for x in r4)), 'n_prompt': sum((x['n_prompt'] or 0 for x in r4)), 'dec': round(sum((x['n'] for x in r4)) / w, 2), 'pp': None, 'ttft': max((x['ttft'] for x in r4)), 'sha': '-'.join((x['sha'] for x in r4)), 'each': [[x['ttft'], x['dec'], x['wall']] for x in r4], 'ns': [x['n'] for x in r4], 'text': x0 if len(r4) == 1 and (x0 := r4[0].get('text')) else None}
        rows.append(row)
    elif name == 'fill4':
        import concurrent.futures as cf
        base = 'http://127.0.0.1:%d' % port
        pr = json.load(urllib.request.urlopen(base + '/props', timeout=30))
        nc = pr['default_generation_settings']['n_ctx']
        one = R['d16k']
        k = len(http(base + '/tokenize', {'content': one})['tokens'])
        row, _ = chat(port, [{'role': 'user', 'content': one + '\n\n' + one[:int(len(one) * (30000 / k - 1))] + '\n\nReply with one word.'}], 2, extra)
        row['turn'] = 0
        rows.append(row)
        try:
            row, _ = chat(port, [{'role': 'user', 'content': picture()}], 40, extra)
            row['turn'] = 1
            rows.append(row)
        except Exception as e:
            rows.append({'turn': 1, 'n': 0, 'err': 'picture: ' + str(e)[:150]})
        n, want = [int(x) for x in (os.environ.get('QB_FILL') or '4:%d' % (nc // 4)).split(':')]
        want -= 1300
        pt = want / k
        with cf.ThreadPoolExecutor(n) as e:
            r4 = list(e.map(lambda i: chat(port, [{'role': 'user', 'content': 'Chat %d.\n' % i + '\n\n'.join(['Part %d.\n' % z + one for z in range(int(pt))] + [one[:int(len(one) * (pt % 1) * 0.98)]]) + '\n\nWrite a long summary.'}], 256, extra)[0], range(n)))
        for i, x in enumerate(r4):
            x.update(turn=2 + i, n_ctx=nc)
            rows.append(x)
        if os.environ.get('QB_FILL_PIC'):
            try:
                row, _ = chat(port, [{'role': 'user', 'content': picture(2560, 1920, seed=25) if os.environ['QB_FILL_PIC'] == 'big' else picture(seed=5)}], 40, extra)
                row['turn'] = 90
                rows.append(row)
            except Exception as e:
                rows.append({'turn': 90, 'n': 0, 'err': 'picture after the fill: ' + str(e)[:150]})
    elif name in ('w_alone', 'w_idle8k', 'w_idle32k'):
        if name != 'w_alone':
            row, _ = chat(port, [{'role': 'user', 'content': R['pp8k' if name == 'w_idle8k' else 'pp32k'] + '\n\nReply with one word.'}], 2, dict(extra, id_slot=1))
            row['turn'] = 9
            row['dec'] = None
            rows.append(row)
        for k in range(2):
            row, _ = chat(port, [{'role': 'user', 'content': 'Write a story of about 400 words about a %s.' % ('lighthouse keeper', 'young baker', 'night train', 'stone bridge', 'lost letter', 'winter market')[(2 * R['_r'] + k) % 6]}], 256, dict(extra, id_slot=0))
            n = row.get('srv_n') or row['n']
            row.update(turn=k, ms_step=1000 * n / (row.get('srv_dec') or row['dec']) / max(1, n - (row.get('draft_acc') or 0)))
            rows.append(row)
    elif name == 'w2k':
        row, _ = chat(port, [{'role': 'user', 'content': R['d16k'][:len(R['d16k']) // 8] + '\n\n' + ask('d0', R)}], 128, extra)
        row['turn'] = 0
        rows.append(row)
    elif name in PP:
        txt = R[name]
        msg = [{'role': 'user', 'content': txt + '\n\nReply with one word.'}]
        row, _ = chat(port, msg, 2, extra)
        row['turn'] = 0
        rows.append(row)
    elif name in DEPTHS:
        fill = R.get(name, '')
        msg = [{'role': 'user', 'content': fill + '\n\n' + ask(name, R) if fill else ask(name, R)}]
        row, _ = chat(port, msg, NDEC, extra)
        row['turn'] = 0
        rows.append(row)
    elif name == 'picture':
        for t in range(3):
            row, _ = chat(port, [{'role': 'user', 'content': picture(seed=t)}], 40, extra)
            row['turn'] = t
            rows.append(row)
    elif name == 'bigpic':
        for t in range(3):
            row, _ = chat(port, [{'role': 'user', 'content': picture(2560, 1920, seed=20 + t)}], 40, extra)
            row['turn'] = t
            rows.append(row)
    elif name == 'repeat':
        row, _ = chat(port, [{'role': 'user', 'content': R['d16k'][-14000:].split('. ', 1)[-1] + '\n\nRepeat the text above word for word from its beginning. Write nothing else.'}], 512, extra)
        row['turn'] = 0
        rows.append(row)
    elif name == 'edit':
        row, _ = chat(port, [{'role': 'user', 'content': 'File util.py:\n' + R['copy'] + '\nRename `cache` to `store` everywhere, put a short comment line above every function and print the whole file, code only.'}], 1024, extra)
        row['turn'] = 0
        rows.append(row)
    elif name == 'edit2':
        for i, x in enumerate(json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'edits.json')))[:2]):
            row, _ = chat(port, [{'role': 'user', 'content': 'File %s:\n```python\n%s\n```\n\nMake these changes and leave every other line as it is:\n%s\n\nReply with the whole changed file, code only.' % (x['name'], x['code'], x['ask'])}], 900, extra)
            row['turn'] = i
            rows.append(row)
    elif name == 'repeat2':
        for i in (0, 1):
            row, _ = chat(port, [{'role': 'user', 'content': code(i + 2 * R.get('_r', 0)) + '\n\nRepeat this file word for word. Reply with the code only.'}], 384, extra)
            row['turn'] = i
            rows.append(row)
    elif name == 'copy':
        msg = [{'role': 'user', 'content': 'File util.py:\n' + R['copy'] + '\nRewrite util.py in full, adding a one-line docstring to every function.'}]
        row, _ = chat(port, msg, 256, extra)
        row['turn'] = 0
        rows.append(row)
    elif name in ('chat', 'agent', 'chateos'):
        if name == 'chateos':
            turns = [('In two sentences, what is a hash map?', 1536), ('In two sentences, how does it handle collisions?', 1536), ('Give one sentence on when to prefer a tree map.', 1536)]
        elif name == 'chat':
            turns = [(ask(c, R), 128) for c in ('chat1', 'chat2', 'chat3')]
        else:
            s = R['agent_seed']
            sys_p = 'You are a coding agent. Read the repository files below and answer precisely.\n'
            turns = [(sys_p + 'File a.py:\n' + words(s, 11000) + '\nTask: list the three functions most likely to be buggy and why.', 384), ('Tool output (grep results):\n' + words(s + 1, 3600) + '\nNow propose a patch for the first one.', 384), ('File b.py:\n' + words(s + 2, 6400) + '\nUpdate the patch so it also covers b.py.', 384), ('Test log:\n' + words(s + 3, 2500) + '\nThe tests fail. Explain why and fix the patch.', 384)]
        msgs = []
        for i, (u, n) in enumerate(turns):
            msgs.append({'role': 'user', 'content': u})
            row, txt = chat(port, msgs, n, extra)
            row['turn'] = i
            rows.append(row)
            msgs.append({'role': 'assistant', 'content': txt})
    elif name == 'qual10':
        for i, q in enumerate(QUAL10):
            row, _ = chat(port, [{'role': 'user', 'content': q}], QUAL_N, extra)
            row['turn'] = i
            rows.append(row)
    elif name == 'many':
        for i, q in enumerate(MANYP[16 * R['_r']:][:16]):
            row, _ = chat(port, [{'role': 'user', 'content': 'Write about ' + q + '.'}], 96, extra)
            row['turn'] = i
            rows.append(row)
    elif name == 'qual':
        for i, q in enumerate(QUALP):
            row, _ = chat(port, [{'role': 'user', 'content': q}], 160, extra)
            row['turn'] = i
            rows.append(row)
    for row in rows:
        row['asks'] = ASKS_V
    return rows

def health(port, path, key=None):
    try:
        with urllib.request.urlopen('http://127.0.0.1:%d%s' % (port, path), timeout=5) as r:
            if r.status != 200:
                return False
            if not key:
                return True
            return bool(json.loads(r.read().decode('utf-8', 'replace')).get(key))
    except Exception:
        return False
STUDIO_WARM_PROMPT = 'The history of the printing press shows how a single technical change can reshape a society. Before movable type, books were copied by hand, which made them rare, costly and often inconsistent. Once presses spread across European cities in the late fifteenth century, printers produced bibles, grammars, calendars, legal codes and pamphlets in large numbers. Literacy rose, scholars compared identical editions, and new ideas moved faster than any authority could control. Merchants used printed tables for prices and distances, while governments learned to publish laws and taxes in standard forms. The same pattern appears with later inventions such as the telegraph, the radio and the internet: a cheaper way to copy and send information changes who can learn, who can argue in public, and how quickly a mistake or a discovery travels. Summarize this paragraph in one sentence.'
OTHER_WARM = [{'role': 'user', 'content': '[case warmup]\nExplain how a hash table finds a value, including collisions and one small example.'}]

def warmups(arm, port, extra, lf):
    if arm.get('studio_warm'):
        if any((str(a) == '--moe-cache-mib' or str(a).startswith('--moe-cache-mib=') for a in arm['cmd'])):
            t = time.time()
            try:
                http('http://127.0.0.1:%d/completion' % port, {'prompt': STUDIO_WARM_PROMPT, 'n_predict': 1, 'temperature': 0.0, 'cache_prompt': False, 'stream': False}, timeout=120)
                lf.write('[qbench] warmup studio: _warm_moe_cache request sent, %.2f s\n' % (time.time() - t))
            except Exception as e:
                lf.write('[qbench] warmup studio: FAILED %s\n' % str(e)[:200])
        else:
            lf.write('[qbench] warmup studio: not sent (no --moe-cache-mib in the argv: Studio skips it too)\n')
    t = time.time()
    try:
        row, _ = chat(port, OTHER_WARM, 128, dict(extra, seed=1))
        lf.write('[qbench] warmup bench fixture: %s tokens, %.2f s\n' % (row.get('n'), time.time() - t))
    except Exception as e:
        lf.write('[qbench] warmup bench fixture: FAILED %s\n' % str(e)[:200])
    lf.flush()
SAME_V = 1
SAME = {'muse': {'enable_thinking': False, 'reasoning_effort': 'low', 'current_date': ''}, 'ink': {'enable_thinking': False, 'reasoning_effort': 'none'}, 'nemo': {'enable_thinking': False, 'reasoning_effort': 'none'}}

def same_prompt(arm):
    c = [str(x) for x in arm['cmd']]
    t = ' '.join(c).lower()
    m = 'muse' if 'glimmer' in t or 'mg30' in t else 'ink' if 'inkling' in t or '_ink_' in t or '_ink.' in t else 'nemo' if 'nemochonk' in t or '_nemo_' in t or '_nemo.' in t else None
    if not m:
        return arm
    arm = dict(arm)
    kw = dict((arm.get('extra_body') or {}).get('chat_template_kwargs') or {})
    if 'llama-server' in os.path.basename(c[0]) or 'other-exe' in os.path.basename(c[0]):
        kw.update(SAME[m])
    else:
        kw['enable_thinking'] = False
    arm['extra_body'] = dict(arm.get('extra_body') or {}, chat_template_kwargs=kw)
    if m in ('ink', 'nemo') and 'llama-server' in os.path.basename(c[0]):
        f = os.path.join(HERE, m + '_nothink.jinja')
        if not os.path.exists(f):
            raise RuntimeError('the kit lacks ' + f)
        if '--chat-template-file' in c:
            i = c.index('--chat-template-file')
            c = c[:i] + c[i + 2:]
        arm['cmd'] = c + ['--chat-template-file', f]
    if 'llama-server' not in os.path.basename(c[0]):
        d = os.path.join(HERE, 'spy')
        os.makedirs(d, exist_ok=True)
        open(os.path.join(d, 'sitecustomize.py'), 'w').write(SPY)
        arm['env'] = dict(arm.get('env') or {}, QB_SPY=d, PYTHONPATH=os.pathsep.join([d] + [x for x in [(arm.get('env') or {}).get('PYTHONPATH') or os.environ.get('PYTHONPATH')] if x]))
    return arm
SPY = '\nimport json, os, sys\ndef _hook():\n    d = os.environ.get("QB_SPY")\n    if not d: return\n    import importlib.abc, importlib.util\n    def log(via, t):\n        try:\n            if os.path.exists(os.path.join(d, "on")): open(os.path.join(d, "seen.jsonl"), "a", encoding="utf-8").write(json.dumps({"via": via, "text": t}) + "\\n")\n        except Exception: pass\n    def wrap(mod):\n        C = mod.Template; r = C.render\n        def render(self, *a, **k):\n            t = r(self, *a, **k); log("template", t); m = sys.modules.get("__main__"); S = getattr(m, "Service", None); f = getattr(S, "render_prompt", None)\n            if f is not None and not getattr(f, "_spy", 0):   # another engine, another engine: the text after their own last changes\n                def g(self, *a, **k): x = f(self, *a, **k); log("engine", x); return x\n                g._spy = 1\n                try: S.render_prompt = g\n                except Exception: pass\n            return t\n        C.render = render\n    class Find(importlib.abc.MetaPathFinder):\n        def find_spec(self, name, path, target=None):\n            if name != "jinja2.environment": return None\n            sys.meta_path.remove(self); s = importlib.util.find_spec(name); e = s.loader.exec_module\n            def ex(m): e(m); wrap(m)\n            s.loader.exec_module = ex; return s\n    sys.meta_path.insert(0, Find())\ntry: _hook()\nexcept Exception: pass\n'

def prompt_seen(arm, port, extra):
    msg = [{'role': 'user', 'content': 'Which day comes after Monday?'}]
    row = {'status': 'prompt', 'via': None}
    d = (arm.get('env') or {}).get('QB_SPY')
    t = None
    try:
        if d:
            for f in ('on', 'seen.jsonl'):
                if os.path.exists(os.path.join(d, f)):
                    os.remove(os.path.join(d, f))
            open(os.path.join(d, 'on'), 'w').close()
        for _ in range(2 if d else 1):
            r, _x = chat(port, msg, 1, extra)
        row['n_prompt'] = r.get('n_prompt')
        try:
            t = http('http://127.0.0.1:%d/apply-template' % port, dict(extra or {}, messages=msg)).get('prompt')
            row['via'] = 'apply-template'
        except Exception:
            pass
        if not t and d and os.path.exists(os.path.join(d, 'seen.jsonl')):
            L = [json.loads(x) for x in open(os.path.join(d, 'seen.jsonl'), encoding='utf-8')]
            L = [x for x in L if 'after Monday' in x['text']]
            L = [x for x in L if x['via'] == 'engine'] or L
            if L:
                t = L[-1]['text']
                row['via'] = 'hook, ' + L[-1]['via']
    except Exception as e:
        row['err'] = str(e)[:200]
    finally:
        if d and os.path.exists(os.path.join(d, 'on')):
            os.remove(os.path.join(d, 'on'))
    if t:
        for b in ('<|begin_of_text|>', '<bos>'):
            t = t[len(b):] if t.startswith(b) else t
        if t.startswith('<s>'):
            t = t[3:]
        row.update(first=t[:400], last=t[-200:], chars=len(t), sha=hashlib.sha1(t.encode()).hexdigest()[:8])
    print('PROMPT', arm['name'], row.get('n_prompt'), 'tokens', row.get('sha'), row['via'], '|', repr((t or '')[:400]), '...', repr((t or '')[-200:]), flush=True)
    return row

def launch(arm, out, rnd, P, scens, rows_f):
    arm = same_prompt(arm)
    log = os.path.join(out, 'srv_%s_r%d.log' % (arm['name'], rnd))
    env = dict(os.environ)
    env.update({k: str(v) for k, v in (arm.get('env') or {}).items()})
    two = len(__import__('glob').glob('/dev/dri/renderD*')) > 1
    if two and (not any((str(x).startswith(('--device', '-dev')) for x in arm.get('argv') or arm.get('cmd') or []))):
        env.setdefault('GGML_VK_VISIBLE_DEVICES', '1')
    port = arm.get('port', 18431)
    lf = open(log, 'w')
    if os.environ.get('QB_PRE_CAT') and (not arm.get('pre')):
        arm['pre'] = ['sh', '-c', "cat '%s' > /dev/null" % os.environ['QB_PRE_CAT']]
    if arm.get('pre'):
        tp = time.time()
        subprocess.run(arm['pre'], timeout=1800)
        lf.write('[qbench] pre %.1f s\n' % (time.time() - tp))
        lf.flush()
    tw = time.time()
    stale = False
    while time.time() - tw < 180:
        busy = port and health(port, arm.get('health', '/health'))
        try:
            mem, util = amd_gpu()
        except Exception:
            mem, util = (-1, -1)
        if os.environ.get('QB_NO_GPU_GUARD') == '1':
            mem, util = (0, 0)
        if not busy and mem < 1500 and (util < 10):
            break
        stale = True
        time.sleep(5)
    lf.write('[qbench] pre-launch gpu mem %s MiB util %s%% port_busy %s waited %.0f s\n' % (mem, util, busy, time.time() - tw))
    lf.flush()
    if stale and (busy or mem >= 1500 or util >= 10):
        rows_f.write(json.dumps({'arm': arm['name'], 'round': rnd, 'status': 'stale_gpu_or_port', 'mem': mem, 'util': util, 'port_busy': bool(busy)}) + '\n')
        rows_f.flush()
        lf.close()
        return
    t0 = time.time()
    p = subprocess.Popen(arm['cmd'], stdout=lf, stderr=subprocess.STDOUT, env=env, start_new_session=True, cwd=arm.get('cwd'))
    smp = Sampler(p.pid)
    smp.start()
    base = {'arm': arm['name'], 'round': rnd, 'pid': p.pid}
    ok = False
    pf = arm.get('port_file')
    if pf and os.path.exists(pf):
        os.remove(pf)
    while time.time() - t0 < arm.get('ready_s', 900):
        if p.poll() is not None:
            break
        if pf:
            if not os.path.exists(pf):
                time.sleep(1)
                continue
            port = int(open(pf).read().strip() or 0)
        if port and health(port, arm.get('health', '/health'), arm.get('health_key')):
            ok = True
            break
        time.sleep(1)
    load_s = time.time() - t0
    if not ok:
        rows_f.write(json.dumps(dict(base, status='no_server', rc=p.poll(), load_s=round(load_s, 1))) + '\n')
        rows_f.flush()
    else:
        R = dict(P['rounds'][rnd % len(P['rounds'])], _lp=P['rounds'][0]['d16k'][:len(P['rounds'][0]['d16k']) // 2], _lp16k=P['rounds'][0]['d16k'])
        R['_r'] = rnd
        extra = arm.get('extra_body') or {}
        if arm.get('skip_warm'):
            lf.write('[qbench] warmups skipped (skip_warm)\n')
            lf.flush()
        else:
            warmups(arm, port, extra, lf)
        rows_f.write(json.dumps(dict(base, **prompt_seen(arm, port, extra))) + '\n')
        rows_f.flush()
        if os.environ.get('QB_WARM_PP8K') == '1' and 'pp8k' in scens:
            try:
                Rw = P['rounds'][(rnd + 1) % len(P['rounds'])]
                scenario(port, 'pp8k', Rw, extra)
            except Exception as e:
                print('pp8k warmup failed', arm['name'], e, flush=True)
        for s in scens:
            lf.write('[qbench] scen %s start %d\n' % (s, time.monotonic_ns()))
            lf.flush()
            try:
                for row in scenario(port, s, R, extra):
                    c = cached(s, row)
                    if c is not None:
                        row['cached_tokens'] = c
                        print('CACHED PROMPT', arm['name'], s, c, 'of', row['n_prompt'], 'tokens: this cell is void', flush=True)
                    rows_f.write(json.dumps(dict(base, status='empty_reply' if not row.get('n') else 'ok' if c is None else 'cached_prompt', scen=s, load_s=round(load_s, 1), **row)) + '\n')
                    rows_f.flush()
                if (row.get('wall') or 0) > float(os.environ.get('QB_GIVEUP') or 1000000000.0):
                    rows_f.write(json.dumps(dict(base, status='gave_up', scen=s, wall=row['wall'])) + '\n')
                    break
            except Exception as e:
                rows_f.write(json.dumps(dict(base, status='req_error', scen=s, err=str(e)[:200], alive=p.poll() is None)) + '\n')
                rows_f.flush()
                if p.poll() is not None:
                    break
    smp.stop = True
    time.sleep(1.2)
    rows_f.write(json.dumps(dict(base, status='peak', vram_mib=smp.vram, free_min_mib=smp.free, rss_mib=smp.rss, load_s=round(load_s, 1))) + '\n')
    rows_f.flush()
    try:
        os.killpg(p.pid, signal.SIGTERM)
        p.wait(30)
    except Exception:
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except Exception:
            pass
    if arm.get('stop'):
        subprocess.run(arm['stop'], env=env, timeout=120, stdout=lf, stderr=subprocess.STDOUT)
    lf.close()
    time.sleep(3)

def run(plan_path, out, only=None, rounds=None, scen=None):
    plan = json.load(open(plan_path))
    P = json.load(open(plan.get('prompts') or os.path.join(HERE, 'prompts.json')))
    for i, Ri in enumerate(P['rounds']):
        Ri.setdefault('pp60k', long_prompt(P, i))
        Ri.setdefault('d32k', 'Two chapters for tonight, set %d.\n\n' % (i + 1) + '\n\n'.join((P['rounds'][(i + k) % len(P['rounds'])]['d16k'] for k in (3, 2))))
        Ri.setdefault('pp8kw', P['rounds'][(i + 2) % len(P['rounds'])]['pp8k'])
        n_r = len(P['rounds'])
        if 'pp64k' not in Ri and all(('d16k' in P['rounds'][j] for j in range(n_r))):
            Ri['pp64k'] = '\n\n'.join((P['rounds'][(i + k) % n_r]['d16k'] for k in (2, 3, 0, 1)))
            Ri['d64k'] = '\n\n'.join((P['rounds'][(i + k) % n_r]['d16k'] for k in (3, 2, 1, 0)))
        if 'pp32k' not in Ri and 'd16k' in Ri:
            Ri['pp32k'] = 'Long reading %d: two chapters follow.\n\n' % (i + 1) + P['rounds'][(i + 1) % len(P['rounds'])]['d16k'] + '\n\n' + Ri['d16k']
    arms = [a for a in plan['arms'] if not only or a['name'] in only]
    scens = scen or plan.get('scenarios') or ['pp512', 'pp8k', 'd0', 'd3k5', 'd16k', 'd64k', 'chat', 'agent', 'copy']
    os.makedirs(out, exist_ok=True)
    rf = open(os.path.join(out, 'rows.jsonl'), 'a')
    n = rounds or plan.get('rounds', 3)
    r0 = plan.get('round0', 0)
    for r in range(r0, r0 + n):
        order = arms[r % len(arms):] + arms[:r % len(arms)]
        for a in order:
            print(time.strftime('%H:%M:%S'), 'round', r, 'arm', a['name'], flush=True)
            launch(a, out, r, P, scens, rf)
    print('=== QBENCH DONE ===', flush=True)
if __name__ == '__main__':
    a = sys.argv[1:]
    if a[0] == 'prep':
        prep(a[1], a[2])
    else:
        only = a[a.index('--only') + 1].split(',') if '--only' in a else None
        rounds = int(a[a.index('--rounds') + 1]) if '--rounds' in a else None
        scen = a[a.index('--scen') + 1].split(',') if '--scen' in a else None
        run(a[1], a[2], only, rounds, scen)
