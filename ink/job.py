# SPDX-License-Identifier: AGPL-3.0-only
import json, os, subprocess, sys, tarfile, time, urllib.request, glob
t0 = time.time(); H = os.path.dirname(os.path.abspath(__file__)); W = os.environ['INK_WORK']; os.makedirs(W + '/out', exist_ok=True)
def sh(c): print('+', c[:200], flush=True); r = subprocess.run(c, shell=True, text=True, capture_output=True); print((r.stdout + r.stderr)[-2500:], flush=True); assert r.returncode == 0, c[:120]
def f(n):
    for d in (H, os.getcwd()):
        if os.path.exists(d + '/' + n): return d + '/' + n
    raise SystemExit('missing ' + n)
n = max(4, min(8, (os.cpu_count() or 8)//2)); print('cpus', n, open('/proc/meminfo').readline(), flush=True)
sh(f"cd {W} && curl -sSL -o a.tgz https://github.com/unslothai/llama.cpp/releases/download/b13171-mix-036ab38/app-b13171-mix-036ab38-linux-x64-cpu.tar.gz && mkdir -p bin && tar xzf a.tgz -C bin && find bin -name '*.so*' | head -40")
L = os.path.dirname(glob.glob(W + '/bin/**/libllama.so*', recursive=True)[0])
sh(f"cd {W} && mkdir -p inc && tar xzf {f('inc.tgz')} -C inc && tar xzf {f('texts.tgz')} -C {W} && ln -sf $(ls {L}/libllama.so* | sort | tail -1) {L}/libllama.so; ln -sf $(ls {L}/libggml.so* | sort | tail -1) {L}/libggml.so; ln -sf $(ls {L}/libggml-base.so* | sort | tail -1) {L}/libggml-base.so; g++ -O2 -std=c++17 -Iinc {f('route_trace.cpp')} -o {L}/route_trace -L{L} -lllama -lggml -lggml-base -Wl,-rpath,{L} || cp {f('route_trace.bin')} {L}/route_trace; chmod +x {L}/route_trace")
m = W + '/Inkling-2-Mini-UD-Q4_K_XL.gguf'
sh(f"curl -sSL --retry 8 --retry-all-errors -C - -o {m} https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/main/Inkling-2-Mini-UD-Q4_K_XL.gguf")
print('model', os.path.getsize(m), round(time.time() - t0), 's', flush=True); assert os.path.getsize(m) == 17629760736
# chat prompts through the model's own template
srv = subprocess.Popen([L + '/llama-server', '-m', m, '-c', '4096', '--port', '8931', '--jinja', '-t', str(n), '--no-warmup'], stdout=open(W + '/srv.log', 'w'), stderr=subprocess.STDOUT)
P = json.load(open(W + '/texts/prompts.json'))
for _ in range(300):
    try: urllib.request.urlopen('http://127.0.0.1:8931/health', timeout=3).read(); break
    except Exception: time.sleep(2)
args = []
for k, msgs in P.items():
    r = urllib.request.Request('http://127.0.0.1:8931/apply-template', json.dumps({'messages': msgs}).encode(), {'Content-Type': 'application/json'})
    open(f'{W}/texts/{k}.chat', 'w').write(json.loads(urllib.request.urlopen(r, timeout=60).read())['prompt'])
    args += [k, f'{W}/texts/{k}.chat', '1', '320']
srv.terminate(); srv.wait()
args += ['doc_wiki', W + '/texts/wiki.txt', '0', '64', 'doc_code', W + '/texts/code.txt', '0', '64']
os.environ['LD_LIBRARY_PATH'] = L
p = subprocess.Popen([L + '/route_trace', m, W + '/out', str(n)] + args, stdout=subprocess.PIPE, stderr=open(W + '/trace.err', 'w'), text=True)
for l in p.stdout: print(l, end='', flush=True)
rc = p.wait(); print('rc', rc, open(W + '/trace.err').read()[-1500:] if rc else '')
sh(f"cd {W}/out && ls -la && tar cf - . | xz -6 -T0 | split -b 4000000 - {os.getcwd()}/ink_routes.xz. && ls -la {os.getcwd()}/ink_routes.xz.*")
print('RESULT', 'PASS' if rc == 0 else 'FAIL', round(time.time() - t0), 's'); sys.exit(rc)
