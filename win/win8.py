import hashlib, os, re, shutil, signal, subprocess, sys, threading, time, urllib.request
W = os.path.abspath(sys.argv[1]).replace('\\', '/')
MS = sys.argv[2]
LIM = float(sys.argv[3]) * 60
T0 = time.time()
H = os.path.dirname(os.path.abspath(__file__))
K = os.path.join(os.path.dirname(H), 'kit')
F8 = W + '/h'
O = F8 + '/out'
MD = F8 + '/m'
os.makedirs(O, exist_ok=True)
os.makedirs(MD, exist_ok=True)
for k in ('HF_TOKEN', 'HUGGING_FACE_HUB_TOKEN', 'GH_TOKEN', 'GITHUB_TOKEN'):
    os.environ.pop(k, None)
os.environ.update(F8=F8, MD=MD, KIND='amd', FAM='gfx1151', F8_SHORT='1', F8_MODELS=MS, DEADLINE=str(int(T0 + LIM)), PYTHONUTF8='1', HF_HUB_DISABLE_IMPLICIT_TOKEN='1', HF_HUB_DISABLE_TELEMETRY='1')
sys.path[:0] = [H, K]
import xe
F = open(O + '/pod.log', 'a', encoding='utf-8', buffering=1)
def say(*a):
    print('[%5d]' % (time.time() - T0), *a, flush=True)
class Tee:

    def write(s, x):
        F.write(x)

    def flush(s):
        F.flush()
REAL = sys.stdout
V = dict((l.split('#')[0].strip().split('=', 1) for l in open(K + '/VERS') if '=' in l))
UT, LT = (V['UT'], V['LT'])
R = 'https://github.com/unslothai/llama.cpp/releases/download/%s/app-%s-windows-x64-' % (UT, UT)
G = 'https://github.com/ggml-org/llama.cpp/releases/download/%s/llama-%s-bin-win-' % (LT, LT)
A = {'u': (R + 'vulkan.zip', '581dd3039cd3cd91abf3603fd4ee9eaa27c68a7dedef6091e5edbf436568d21d'), 'l': (G + 'vulkan-x64.zip', 'b22d89c95c3f298df032a2192d6a658e035731593864280e5494e52e9066d2f5'), 'lr': (G + 'rocm-10.0-x64.zip', None)}
def get(k):
    u, want = A[k]
    p = W + '/dl/' + os.path.basename(u)
    os.makedirs(W + '/dl', exist_ok=True)
    for i in range(6):
        try:
            h = hashlib.sha256()
            with urllib.request.urlopen(urllib.request.Request(u, headers={'User-Agent': 'bench-fetch/1.0'}), timeout=120) as r, open(p, 'wb') as o:
                while (b := r.read(1 << 22)):
                    o.write(b)
                    h.update(b)
            open(O + '/bin_sha.txt', 'a').write('%s %s\n' % (h.hexdigest(), u))
            if want and h.hexdigest() != want:
                raise SystemExit('SHA WRONG ' + k)
            d = xe.unpack(p, W + '/un_' + k)
            shutil.move(d, F8 + '/bins/' + k)
            return
        except OSError as e:
            say('package', k, 'again:', type(e).__name__)
            time.sleep(8)
    raise SystemExit('package %s not fetched' % k)
def setup():
    J = {}
    os.makedirs(F8 + '/bins', exist_ok=True)

    def run(n, f):

        def g():
            try:
                J[n] = f()
            except BaseException as e:
                J[n] = None
                F.write('SETUP %s FAILED %r\n' % (n, e))
                say('setup step', n, 'failed:', type(e).__name__)
        t = threading.Thread(target=g)
        t.start()
        return t

    def studio():
        c = open(K + '/STUDIO_COMMIT').read().strip()
        d = F8 + '/unsloth'
        os.makedirs(d, exist_ok=True)
        for a in (['init', '-q', '.'], ['fetch', '-q', '--depth', '1', 'https://github.com/unslothai/unsloth', c], ['checkout', '-q', 'FETCH_HEAD']):
            subprocess.run(['git', *a], cwd=d, check=True, timeout=1500, stdout=F, stderr=F)
        open(d + '/COMMIT_OK', 'w').write(c)
    T = [run('models', lambda: subprocess.run([sys.executable, '-X', 'utf8', K + '/dl8.py', MD, O, *MS.split()], check=True, stdout=F, stderr=F)), run('studio', studio), run('python', lambda: xe.capture_python(F8, O)), run('strata', lambda: xe.strata_install(F8, O)), run('runtime', lambda: xe.rocm_runtime(F8, O))] + [run('package ' + k, lambda k=k: get(k)) for k in A]
    [t.join() for t in T]
    return J
def main():
    sys.stdout = Tee()
    J = setup()
    sys.stdout = REAL
    say('setup done:', {k: 'ok' if k in J else '-' for k in J})
    sys.stdout = Tee()
    n = int(subprocess.run(['powershell', '-NoProfile', '-Command', '(Get-CimInstance Win32_Processor | Measure-Object -Property NumberOfCores -Sum).Sum'], capture_output=True, text=True, timeout=120).stdout.strip().splitlines()[-1])
    open(O + '/host.txt', 'w').write('Core(s) per socket: %d\nSocket(s): 1\nWindows\n' % n)
    open(F8 + '/bins/u/PKG_TAG', 'w').write(UT)
    rd = J.get('runtime') or []
    PT = lambda b: os.pathsep.join([os.path.normpath(F8 + '/bins/' + b)] + (list(rd) if b == 'lr' else []) + [os.environ['PATH']])
    for b in A:
        if not os.path.isdir(F8 + '/bins/' + b):
            continue
        t = ''.join((subprocess.run([F8 + '/bins/' + b + '/llama-server.exe', x], capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=300, env=dict(os.environ, PATH=PT(b))).stdout for x in ('--version', '--list-devices')))
        open(O + '/version_%s.txt' % b, 'w').write(t)
        x = subprocess.run([F8 + '/bins/' + b + '/llama-server.exe', '--help'], capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=300, env=dict(os.environ, PATH=PT(b)))
        open(O + '/help_%s.txt' % b, 'w').write(x.stdout + x.stderr)
    py = F8 + '/venv_cap/Scripts/python.exe'
    t = ''
    for i in range(20):
        r = subprocess.run([py, '-X', 'utf8', '-c', "import sys; sys.path.insert(0, r'%s/unsloth/studio/backend'); from core.inference import llama_cpp; from routes import inference; print('IMPORT_OK')" % F8], capture_output=True, text=True, timeout=600)
        t = r.stdout + r.stderr
        m = re.findall("No module named '([A-Za-z0-9_]*)", t)
        if 'IMPORT_OK' in t or not m:
            break
        xe.pip(py, ['-q', {'yaml': 'pyyaml', 'jwt': 'pyjwt', 'PIL': 'pillow', 'dotenv': 'python-dotenv', 'multipart': 'python-multipart', 'sklearn': 'scikit-learn'}.get(m[-1], m[-1])], O, 'capdeps')
    open(O + '/capimport.txt', 'w').write(t)
    REAL.write('backend import %s\n' % ('IMPORT_OK' in t))
    REAL.flush()
    os.getloadavg = lambda: (0.0, 0.0, 0.0)
    signal.SIGKILL = signal.SIGTERM

    def killpg(pid, sig):
        subprocess.run(['taskkill', '/F', '/T', '/PID', str(pid)], capture_output=True)
    os.killpg = killpg
    import f8
    f8.PY, f8.EXE = (py, '.exe')
    f8.LIB = lambda b, e: dict(e, PATH=PT(b))
    se = {k: v for k, v in xe.strata_env(F8).items() if k in ('LOCALAPPDATA', 'STRATA_DATA_DIR', 'STRATA_NO_PATH')}
    f8.senv = lambda: dict(se)
    f8.SLD = se['STRATA_DATA_DIR'].replace('\\', '/') + '/launch'
    f8.ram = lambda: 124 << 30
    f8.sterm = lambda: (xe.strata_term(F8), xe.strata_python(xe.strata_term(F8)))
    f8.wipe_chats = lambda: [sys.executable, '-c', "import glob, shutil; [shutil.rmtree(d, True) for d in glob.glob(r'%s/lad/**/conversations', recursive=True)]" % (F8 + '/shome')]
    f8.stbin = lambda *a, **k: subprocess.run([*(xe.strata_cli(F8) or ['no-strata']), *a], stdin=subprocess.DEVNULL, env=dict(os.environ, **se, **k.pop('env', {})), **k)

    def rf(fs):
        for p in fs:
            with open(p, 'rb') as x:
                while x.read(1 << 24):
                    pass

    def skill():
        f8.stbin('launch', '--stop', stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=120)
        time.sleep(3)
        subprocess.run(['powershell', '-NoProfile', '-Command', 'Get-CimInstance Win32_Process -Filter "Name = \'python.exe\'" | Where-Object { $_.CommandLine -like \'*serve.server*\' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force }; Get-Process | Where-Object { $_.Path -like \'*\\strata*\' -and $_.ProcessName -like \'strata*\' } | Stop-Process -Force'], capture_output=True, timeout=120)
        time.sleep(3)
    f8.read_files, f8.skill = (rf, skill)
    ol, oc = (f8.llama, f8.lcand)

    def llama(name, b, m, argv, env=None, warm=False):
        return ol(name, 'lr' if argv[0] == '@lr' else b, m, argv[1:] if argv[0] == '@lr' else argv, env, warm)

    def lcand(m):
        c = oc(m)
        if os.path.isdir(F8 + '/bins/lr') and re.search('(ROCm|HIP)\\d', open(O + '/version_lr.txt').read()):
            for k in ('cachefit', 'cachefit_nodraft', 'fit', 'fit_nodraft'):
                if k in c:
                    c[k + '~hip'] = ['@lr'] + c[k]
        return c
    f8.llama, f8.lcand = (llama, lcand)

    def beat():
        while True:
            time.sleep(60)
            s = open(O + '/pod.log', encoding='utf-8', errors='replace').read()
            REAL.write('[%5d] %d cells started\n' % (time.time() - T0, s.count('] start ')))
            REAL.flush()
    threading.Thread(target=beat, daemon=True).start()
    try:
        f8.main('auto')
    except f8.Later as e:
        f8.log('later:', e)
    bad = [m for m in MS.split() if not os.path.exists(O + '/main_%s/COMPLETE' % m)]
    REAL.write('models not complete: %s\n' % (bad or 'none'))
    REAL.flush()
    os._exit(1 if bad else 0)
if __name__ == '__main__':
    try:
        main()
    except BaseException as e:
        import traceback
        F.write(traceback.format_exc())
        REAL.write('ended with %s in line %s\n' % (type(e).__name__, traceback.extract_tb(e.__traceback__)[-1].lineno))
        REAL.flush()
        os._exit(2)
