import hashlib, os, subprocess, sys, time, urllib.request, zipfile
W = os.path.abspath(sys.argv[1]).replace('\\', '/')
K = os.path.dirname(os.path.abspath(__file__))
F8 = W + '/h'
O = F8 + '/out'
MD = F8 + '/m'
for k in ('HF_TOKEN', 'HUGGING_FACE_HUB_TOKEN', 'GH_TOKEN', 'GITHUB_TOKEN'):
    os.environ.pop(k, None)
os.environ.update(F8=F8, MD=MD, MAXMIN=sys.argv[3], PYTHONUTF8='1')
[os.makedirs(x, exist_ok=True) for x in (O, MD, F8 + '/bins')]
UT = [l for l in open(K + '/VERS') if l.startswith('UT=')][0].split('#')[0].strip()[3:]
SHA = '581dd3039cd3cd91abf3603fd4ee9eaa27c68a7dedef6091e5edbf436568d21d'

def main():
    log = open(O + '/dl.log', 'w', encoding='utf-8')
    d = subprocess.Popen([sys.executable, '-X', 'utf8', K + '/dl8.py', MD, O, sys.argv[2]], stdout=log, stderr=log)
    z = W + '/u.zip'
    h = ''
    for i in range(6):
        try:
            with urllib.request.urlopen(urllib.request.Request('https://github.com/unslothai/llama.cpp/releases/download/%s/app-%s-windows-x64-vulkan.zip' % (UT, UT), headers={'User-Agent': 'bench-fetch/1.0'}), timeout=120) as r, open(z, 'wb') as o:
                while (b := r.read(1 << 22)):
                    o.write(b)
            h = hashlib.sha256(open(z, 'rb').read()).hexdigest()
            break
        except OSError as e:
            print('package again:', type(e).__name__, flush=True)
            time.sleep(8)
    if h != SHA:
        print('package sha wrong')
        d.wait()
        return 4
    zipfile.ZipFile(z).extractall(W + '/un')
    u = next((r for r, _, f in os.walk(W + '/un') if 'llama-server.exe' in f))
    os.rename(u, F8 + '/bins/u')
    print('models: rc', d.wait(), flush=True)
    pl = K + '/plan_%s.json' % sys.argv[2]
    p = open(pl, encoding='utf-8').read().replace('@H@/kit', K.replace('\\', '/')).replace('@H@', F8)
    open(pl, 'w', encoding='utf-8').write(p)
    os.environ['PATH'] = os.path.normpath(F8 + '/bins/u') + os.pathsep + os.environ['PATH']
    return subprocess.run([sys.executable, '-X', 'utf8', '-u', K + '/drafts.py', O + '/drafts', K + '/cfg.json']).returncode
try:
    r = main()
except Exception as e:
    import traceback
    open(O + '/error.txt', 'w', encoding='utf-8').write(traceback.format_exc())
    print('ended with', type(e).__name__, 'in line', traceback.extract_tb(e.__traceback__)[-1].lineno)
    r = 2
open(O + '/rc', 'w').write(str(r))
sys.stdout.flush()
os._exit(r)
