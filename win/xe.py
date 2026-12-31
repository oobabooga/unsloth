import argparse, concurrent.futures as cf, glob, hashlib, json, os, re, shutil, subprocess, sys, tarfile, time, urllib.request, zipfile
HERE = os.path.dirname(os.path.abspath(__file__))
for k in ('HF_TOKEN', 'HUGGING_FACE_HUB_TOKEN', 'GH_TOKEN', 'GITHUB_TOKEN'):
    os.environ.pop(k, None)
WIN = os.name == 'nt'
EXE = '.exe' if WIN else ''
EX = {'chat_template_kwargs': {'enable_thinking': False}}
REL = 'https://github.com/unslothai/llama.cpp/releases/download/b13729-mix-2232914/'
UP = 'https://github.com/ggml-org/llama.cpp/releases/download/b13810/'
ASSETS = {'linux': {'u': (REL + 'app-b13729-mix-2232914-linux-x64-rocm-gfx1151.tar.gz', 'd6cb0d5c6842687c5f2b3c691151b5e8f6f1bb5e4c51782bf7adf3da4c90abe1'), 'uvk': (REL + 'app-b13729-mix-2232914-linux-x64-vulkan.tar.gz', 'c4d3aa4d4edaa5baa5fe243d90aa2ae0f1388f6438d4ff8d32a3f68b2deb0a8e'), 'mv': (UP + 'llama-b13810-bin-ubuntu-vulkan-x64.tar.gz', '844df871a1cf1a080d92d61318f2ce6608589b24d2585fd34e65ae47c57093d9')}, 'windows': {'u': (REL + 'app-b13729-mix-2232914-windows-x64-rocm-gfx1151.zip', 'c24858995003cdb03149e77201f012cef475b3d26ca6d007f3bd1b9174f7d94c'), 'uvk': (REL + 'app-b13729-mix-2232914-windows-x64-vulkan.zip', '3914664b9c0fb5f75aa46f1a6a8cfc457a3b7f2b9f6dbadc48593a86601d8b13'), 'm': (UP + 'llama-b13810-bin-win-rocm-10.0-x64.zip', 'c596523e21db14d86c56bf3865287c0dc93011d807a85f6448a964edd47f9fe5'), 'mv': (UP + 'llama-b13810-bin-win-vulkan-x64.zip', '7850b6925a12084c97f459ef95c710d979319f3fa1975d5f10f797418b9eb87a')}}
PKG = 'b13729-mix-2232914'
PKGN = 'b13729-mix-8561dd4'
RELN = 'https://github.com/unslothai/llama.cpp/releases/download/' + PKGN + '/app-' + PKGN
ASSETS['linux']['un'] = (RELN + '-linux-x64-rocm-gfx1151.tar.gz', '80dbb86fed3f6eab1a211592f5893b16aa73e000e41f6f521667091bcbb0a35f')
ASSETS['windows']['unvk'] = (RELN + '-windows-x64-vulkan.zip', '581dd3039cd3cd91abf3603fd4ee9eaa27c68a7dedef6091e5edbf436568d21d')
VK = ('uvk', 'mv', 'unvk')
Q4 = 'unsloth/Qwen4-35B-A3B-GGUF'
NEW = 'b068eeccbecff93347583944ec4d42bca763b8ce'
OLD = '85a51187d937d87d799be9a10fa30732ee31432c'
G = 'unsloth/gemma-4-26B-A4B-it-GGUF'
GR = 'c099eb48e663fd284577b04978a94ffccb261841'
Q38 = 'unsloth/Qwen3.8-27B-GGUF'
Q38R = '4af51b3542f775b0a8e4b310bfb3f17e01c306c9'
INK = 'unsloth/Inkling-2-Mini-GGUF'
INKR = '8078d149286eec7193795413b9e0643da6d11fa1'
MG = 'unsloth/Muse-Glimmer-1.5-30B-GGUF'
MGR = '29b3d2c34632b7d5f2df1a915c00cba1657d00b2'
NM = 'unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF'
NMR = '25d0e9572ce7fec24a70273d1b1e745f5f052290'
Q59 = 'unsloth/Qwen3.5-9B-GGUF'
Q59R = '3885219b6810b007914f3a7950a8d1b469d598a5'
MODELS = {'q4q4': [(Q4, NEW, 'UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf', 'a890a0e126b8'), (Q4, NEW, 'UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf', '419b93856e79'), (Q4, NEW, 'MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf', '641fb7844ce5'), (Q4, NEW, 'MTP/dflash-Qwen4-35B-A3B-Q4_K_M.gguf', '6105d5449d57')], 'g26': [(G, GR, 'gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf', 'ef728c8e0c33'), (G, GR, 'mtp-gemma-4-26B-A4B-it.gguf', '6326fb9f5e48')], 'mg30': [(MG, MGR, 'Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf', '638bff03d01a'), (MG, MGR, 'dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf', '06617fd223cf')], 'ink': [(INK, INKR, 'Inkling-2-Mini-UD-Q4_K_XL.gguf', 'e64276656f07'), (INK, INKR, 'dspark-Inkling-2-Mini-Q8_0.gguf', '3da00cf7c31b'), (INK, INKR, 'dspark-Inkling-2-Mini-Q8_0_Old.gguf', '2ec78510da83')], 'q38': [(Q38, Q38R, 'Qwen3.8-27B-UD-Q4_K_XL.gguf', '2a5f3565f39c')], 'q54': [('unsloth/Qwen3.5-4B-GGUF', 'e87f176479d0855a907a41277aca2f8ee7a09523', 'Qwen3.5-4B-UD-Q4_K_XL.gguf', 'b252c5610a42')], 'nemo': [(NM, NMR, 'UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf', 'acaa1922b5c5'), (NM, NMR, 'UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00002-of-00002.gguf', 'c874ab8b2eac'), (NM, NMR, 'mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf', '634a6f417421')], 'q59': [(Q59, Q59R, 'Qwen3.5-9B-UD-Q4_K_XL.gguf', '6f5d30666c2d')]}
NSHARD = {'q4q4': 2, 'nemo': 2}
STRATA_OLD = {'q4q4': (Q4, OLD, 'UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf', 'c70ce391c1a6bb464837e52c5c5648292cb48b7ab38fb01b2238ed0676b97cb8')}
STRATA_FAM = {'q4q4': ('qwen4-35b-a3b', 'UD-Q4_K_XL'), 'ink': ('inkling-2-mini', 'UD-Q4_K_XL')}
STRATA_ARGS = {'q4q4': ['--mtp', 'on', '--set', 'spec=4'], 'ink': ['--draft', 'off']}
OURS_DRAFT = {}
STRATA_VER = 'v0.2.47'
START = time.time()
R27 = ('3260a77d6f04ad2a5b227b1915b6a1d148140fad', 'df7f699db92f4950ec820c89925eb40d912ea6a4c3f0388610b37ffe8a9421e6')
ROCM_VER = '10.0.0'
ROCM_IDX = 'https://stable.repo.amd.com/rocm/whl-next/'
TORCH_IDX = ['https://repo.amd.com/rocm/whl/gfx1151/', 'https://repo.amd.com/rocm/whl-multi-arch/']
CAP_DEPS = ['fastapi', 'pydantic', 'structlog', 'huggingface_hub>=1.32', 'psutil', 'gguf', 'json5', 'jinja2', 'httpx', 'packaging', 'typer', 'cryptography', 'pyjwt', 'python-multipart', 'pyyaml', 'requests', 'sqlalchemy', 'aiofiles', 'uvicorn', 'orjson']
DROP = {'-m': 1, '--model': 1, '--port': 1, '--host': 1, '--alias': 1, '--slot-save-path': 1, '--api-key-file': 1, '--api-key': 1, '--video-ffmpeg-dir': 1}
SHAS = {}
DRY = None
PORT = int(os.environ.get('F3_PORT', '18431'))
def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)
def load_shas():
    p = os.path.join(HERE, 'model_sha.json')
    for k, (sha, size) in json.load(open(p, encoding='utf-8')).items():
        SHAS[k] = (sha, size)
def full_sha(repo, rev, path, short):
    s = SHAS.get('%s@%s/%s' % (repo, rev, path))
    if not s or not s[0].startswith(short[:12]):
        raise SystemExit('sha table mismatch for %s %s' % (path, short))
    return s[0]
def fetch(url, dest, sha):
    if os.path.exists(dest + '.ok'):
        return 'have %s' % os.path.basename(dest)
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    if DRY:
        src = os.path.join(DRY, 'dl', os.path.basename(dest))
        sf = glob.glob(os.path.join(os.environ.get('F3_SFAKE', '/nonexistent'), '*', os.path.basename(dest)))
        if os.path.exists(src):
            shutil.copy(src, dest)
        elif sf:
            os.symlink(os.path.abspath(sf[0]), dest)
        else:
            open(dest, 'wb').write(b'GGUF-fake ' + os.path.basename(dest).encode())
        open(dest + '.ok', 'w').close()
        return 'DRY %s' % os.path.basename(dest)
    last = None
    for _ in range(8):
        try:
            h = hashlib.sha256()
            n = 0
            t0 = time.time()
            req = urllib.request.Request(url, headers={'User-Agent': 'bench-fetch/1.0'})
            with urllib.request.urlopen(req, timeout=120) as r, open(dest, 'wb') as o:
                for b in iter(lambda: r.read(16 << 20), b''):
                    o.write(b)
                    h.update(b)
                    n += len(b)
            if h.hexdigest() != sha:
                last = 'SHA_BAD %s got %s want %s' % (url, h.hexdigest(), sha)
                continue
            open(dest + '.ok', 'w').close()
            return 'SHA_OK %s %s (%.2f GB in %.0f s)' % (os.path.basename(dest), sha[:12], n / 1000000000.0, time.time() - t0)
        except Exception as e:
            last = '%s: %s' % (type(e).__name__, e)
            time.sleep(10)
    raise RuntimeError('DL_FAIL %s %s' % (url, last))
def hf(repo, rev, path):
    return 'https://huggingface.co/%s/resolve/%s/%s' % (repo, rev, path)
def link(src, dst):
    if os.path.exists(dst):
        return
    try:
        os.link(src, dst)
    except Exception:
        shutil.copy(src, dst)
def model_jobs(W, models, strata):
    jobs = []
    for m in models:
        d = os.path.join(W, 'm', m)
        for repo, rev, path, short in MODELS[m]:
            jobs.append((hf(repo, rev, path), os.path.join(d, os.path.basename(path)), full_sha(repo, rev, path, short)))
        if False:
            repo, rev, path, sha = STRATA_OLD[m]
            jobs.append((hf(repo, rev, path), os.path.join(W, 'm', 'old', os.path.basename(path)), sha))
    return (jobs, [])
def unpack(arc, dest):
    os.makedirs(dest, exist_ok=True)
    if arc.endswith('.zip'):
        zipfile.ZipFile(arc).extractall(dest)
    else:
        tarfile.open(arc).extractall(dest)
    return os.path.dirname(next((os.path.join(r, 'llama-server' + EXE) for r, _, fs in os.walk(dest) if 'llama-server' + EXE in fs)))
def env_for(d, extra_dirs=()):
    e = dict(os.environ)
    ds = [d] + [x for x in extra_dirs if x]
    if WIN:
        e['PATH'] = os.pathsep.join(ds + [e.get('PATH', '')])
    else:
        e['LD_LIBRARY_PATH'] = os.pathsep.join(ds + [e.get('LD_LIBRARY_PATH', '')])
    return e
def probe(name, d, O, extra_dirs=()):
    out = ''
    for args in (['--version'], ['--list-devices'], ['--help']):
        try:
            r = subprocess.run([os.path.join(d, 'llama-server' + EXE)] + args, capture_output=True, text=True, env=env_for(d, extra_dirs), timeout=300, encoding='utf-8', errors='replace')
            t = r.stdout + r.stderr
            if args == ['--help']:
                open(os.path.join(O, 'help_%s.txt' % name), 'w', encoding='utf-8').write(t)
                continue
            out += '$ %s %s (rc %s)\n%s\n' % (name, ' '.join(args), r.returncode, t[-2500:])
        except Exception as e:
            out += '$ %s %s: %s\n' % (name, ' '.join(args), e)
    open(os.path.join(O, 'version_%s.txt' % name), 'w', encoding='utf-8').write(out)
    log(out)
    return out
def flags_of(O, name):
    try:
        f = set(re.findall('(?<![\\w-])(--?[a-zA-Z][\\w-]*)', open(os.path.join(O, 'help_%s.txt' % name), encoding='utf-8', errors='replace').read()))
        return f if len(f) >= 50 else None
    except Exception:
        return None
def has_gpu(txt, vk=False):
    return any((t in txt for t in (('Vulkan0',) if vk else ('ROCm0', 'HIP0'))))
def venv(W, name):
    vd = os.path.join(W, name)
    py = os.path.join(vd, 'Scripts' if WIN else 'bin', 'python' + EXE)
    if not os.path.exists(py):
        if subprocess.run([sys.executable, '-m', 'venv', vd], timeout=600).returncode or not os.path.exists(py):
            subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--user', 'virtualenv'], timeout=900)
            subprocess.run([sys.executable, '-m', 'virtualenv', '-q', vd], check=True, timeout=900)
        subprocess.run([py, '-m', 'pip', 'install', '-q', '--upgrade', 'pip'], timeout=600)
    return (vd, py)
def pip(py, args, O, tag, timeout=2400):
    e = {k: v for k, v in os.environ.items() if not k.startswith('PIP_')}
    e['PIP_CONFIG_FILE'] = os.devnull
    r = subprocess.run([py, '-m', 'pip', 'install', '--disable-pip-version-check'] + args, capture_output=True, text=True, timeout=timeout, encoding='utf-8', errors='replace', env=e)
    open(os.path.join(O, 'pip_%s.log' % tag), 'a', encoding='utf-8').write('$ %s\nrc %s\n%s\n%s\n' % (args, r.returncode, r.stdout[-6000:], r.stderr[-6000:]))
    log('pip', tag, 'rc', r.returncode, r.stderr[-600:] if r.returncode else '')
    return r.returncode == 0
def rocm_runtime(W, O):
    if DRY:
        return []
    vd, py = venv(W, 'rocm_rt')
    ok = any((pip(py, ['--index-url', ROCM_IDX, 'rocm[%s]==%s' % (ex, ROCM_VER)], O, 'rocm_rt') for ex in ('libraries,devel,device-gfx1151', 'libraries,devel')))
    if not ok:
        return []
    sdk = os.path.join(vd, 'Scripts' if WIN else 'bin', 'rocm-sdk' + EXE)
    ri = subprocess.run([sdk, 'init'], capture_output=True, text=True, timeout=1800)
    log('rocm-sdk init rc', ri.returncode, (ri.stdout + ri.stderr)[-800:])
    q = lambda k: subprocess.run([sdk, 'path', k], capture_output=True, text=True, timeout=600).stdout.strip()
    root, binp = (q('--root'), q('--bin'))
    dirs = [binp] if WIN else [x for x in (os.path.join(root, 'lib'), os.path.join(root, 'lib', 'rocm_sysdeps', 'lib')) if root and os.path.isdir(x)]
    if not root:
        pats = ['amdhip64*.dll', 'rocblas.dll', 'hipblas.dll', 'hipblaslt.dll'] if WIN else ['libamdhip64.so*', 'librocblas.so*', 'libhipblas.so*', 'libhipblaslt.so*']
        dirs = sorted({os.path.dirname(f) for pt in pats for f in glob.glob(os.path.join(vd, '**', pt), recursive=True)})
    open(os.path.join(O, 'rocm_rt.txt'), 'w', encoding='utf-8').write('root %s\nbin %s\ndirs %s\n' % (root, binp, dirs))
    return dirs
def capture_python(W, O):
    vd, py = venv(W, 'venv_cap')
    ok = False
    if not DRY:
        for idx in TORCH_IDX:
            if pip(py, ['--no-deps', '--index-url', idx, 'torch'], O, 'torch', timeout=3000):
                pip(py, ['--index-url', idx, '--extra-index-url', 'https://pypi.org/simple', 'torch', 'numpy'], O, 'torch', timeout=3000)
                ok = True
                break
    t = subprocess.run([py, '-c', "import torch;print(torch.__version__, torch.version.hip, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '-')"], capture_output=True, text=True, timeout=600)
    msg = 'torch install ok=%s: %s %s' % (ok, t.stdout.strip(), t.stderr[-800:])
    open(os.path.join(O, 'torch_check.txt'), 'w', encoding='utf-8').write(msg)
    log(msg)
    pip(py, ['-q'] + CAP_DEPS, O, 'capdeps')
    return (py, 'True' in t.stdout)
def strata_env(W):
    h = os.path.join(W, 'shome')
    e = dict(os.environ)
    if WIN:
        e.update({'LOCALAPPDATA': os.path.join(h, 'lad'), 'STRATA_DATA_DIR': os.path.join(h, 'lad', 'Strata'), 'STRATA_NO_PATH': '1'})
    else:
        e.update({'HOME': h, 'XDG_DATA_HOME': os.path.join(h, '.local', 'share'), 'XDG_STATE_HOME': os.path.join(h, '.local', 'state'), 'XDG_CACHE_HOME': os.path.join(h, '.cache'), 'XDG_CONFIG_HOME': os.path.join(h, '.config'), 'STRATA_BIN_DIR': os.path.join(h, '.local', 'bin')})
    os.makedirs(h, exist_ok=True)
    return e
def strata_install(W, O):
    if DRY:
        return None
    e = strata_env(W)
    d = os.path.join(W, 'strata_dl')
    os.makedirs(d, exist_ok=True)
    name = 'install.ps1' if WIN else 'install.sh'
    url = 'https://github.com/Niko1221/Strata/releases/download/%s/%s' % (STRATA_VER, name)
    try:
        urllib.request.urlretrieve(url, os.path.join(d, name))
    except Exception as ex:
        log('strata installer download failed', ex)
        return None
    cmd = ['powershell', '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', os.path.join(d, name)] if WIN else ['sh', os.path.join(d, name)]
    e['STRATA_FEED'] = 'https://github.com/Niko1221/Strata/releases/download/%s' % STRATA_VER
    r = subprocess.run(cmd, capture_output=True, text=True, env=e, timeout=1800, encoding='utf-8', errors='replace', cwd=d)
    open(os.path.join(O, 'strata_install.log'), 'w', encoding='utf-8').write('rc %s\n%s\n%s' % (r.returncode, r.stdout, r.stderr))
    log('strata install rc', r.returncode, (r.stdout + r.stderr)[-1200:])
    s = strata_cli(W)
    if s:
        v = subprocess.run(s + ['--version'], capture_output=True, text=True, env=e, timeout=300, encoding='utf-8', errors='replace')
        log('strata --version:', (v.stdout + v.stderr)[-300:])
    return s
def strata_term(W):
    base = os.path.join(W, 'shome', 'lad', 'Strata', 'terminal') if WIN else os.path.join(W, 'shome', '.local', 'share', 'strata', 'terminal')
    ts = sorted((x for x in glob.glob(os.path.join(base, '*')) if os.path.isdir(x) and (not x.endswith('current')) and os.path.exists(os.path.join(x, 'strata.py'))))
    return ts[-1] if ts else None
def strata_cli(W):
    T = strata_term(W)
    if not T:
        return None
    py = strata_python(T)
    return [py, os.path.join(T, 'strata.py')] if py else None
def strata_python(T):
    for p in (['python', 'python.exe'], ['python', 'bin', 'python3.12'], ['python', 'bin', 'python3'], ['python', 'Scripts', 'python.exe']):
        if os.path.exists(os.path.join(T, *p)):
            return os.path.join(T, *p)
    c = glob.glob(os.path.join(T, 'python', '**', 'python3*' if not WIN else 'python.exe'), recursive=True)
    return c[0] if c else None
def port_busy(port):
    import socket
    s = socket.socket()
    s.settimeout(1)
    try:
        return s.connect_ex(('127.0.0.1', port)) == 0
    finally:
        s.close()
STRATA_SW = {}
def has_spec(argv):
    return '--spec-type' in argv and argv[argv.index('--spec-type') + 1] != 'none' or '--spec-default' in argv
