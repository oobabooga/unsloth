"""Use only an isolated temporary root, no credentials and no persistent cache."""
import hashlib, os, sys, shutil, subprocess, tarfile, zipfile, time, json, urllib.request, platform
from pathlib import Path
WIN = os.name == 'nt'
ROOT = Path.cwd().resolve()
HERE = Path(__file__).resolve().parent
REVS = {
    'A': ('a7d18db55548364e40d2598a3c6474cb42ffe350','ec8b6d5b3bb72a691a5fd126e5e48c9dff39fe6545e4c370f553afc2d3fea44e'),
    'B': ('7269aeb994c89a67200123c33ec4b20967bf9946','db0b6794dc07386f33ff4930a31b66a597457979d716514c52c5814ca35947e2')
}
def sha256(path):
    with open(path,'rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def download(url,dest,digest):
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url,timeout=90) as response, open(dest,'wb') as f:
                shutil.copyfileobj(response, f, 1024*1024)
            if sha256(dest)!=digest:
                raise ValueError('digest mismatch')
            print('Verified',dest.name,digest,flush=True)
            return
        except (OSError, ValueError) as err:
            print('Download',dest.name,'attempt',attempt+1,type(err).__name__,getattr(err,'code',''),flush=True)
            time.sleep(2*(attempt+1))
    raise RuntimeError('could not verify '+dest.name)

def setup():
    print('System',platform.system(),platform.release(),sys.version.split()[0],flush=True)
    for arm,(sha,digest) in REVS.items():
        target=ROOT/arm
        def git(*args):
            return subprocess.check_output(['git','-c','core.autocrlf=false','-c','core.longpaths=true','-C',str(target),*args],text=True,timeout=150).strip()
        target.mkdir()
        git('init','-q')
        git('fetch','-q','--depth=1','--no-tags','https://github.com/unslothai/unsloth.git',sha)
        if git('rev-parse','FETCH_HEAD')!=sha: raise RuntimeError('wrong commit')
        git('checkout','-q','FETCH_HEAD','--','studio/backend')
        if sha256(target/'studio/backend/core/inference/llama_cpp.py')!=digest: raise ValueError('wrong backend')
        print('VERIFIED',arm,sha,digest,flush=True)

def environment(arm):
    home=ROOT/('home'+arm)
    home.mkdir(exist_ok=True)
    env=os.environ.copy()
    for k in list(env):
        if any(key in k.upper() for key in ('TOKEN','PASSWORD','SECRET','API_KEY','GITHUB_','ACTIONS_','UNSLOTH_','LLAMA_')):
            env.pop(k,None)
    return dict(env, HOME=str(home), USERPROFILE=str(home), XDG_CACHE_HOME=str(home/'cache'),
                UNSLOTH_HOME=str(home/'unsloth'),UNSLOTH_STUDIO_HOME=str(home/'unsloth/studio'),
                HF_HUB_OFFLINE='1',HF_HOME=str(home/'hf'),UNSLOTH_DISABLE_AUTO_UPDATES='1',
                DO_NOT_TRACK='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONUTF8='1',
                PYTHONDONTWRITEBYTECODE='1')

def native():
    tag='b13171-mix-b01aa90'
    suffix,digest=('windows-x64-rocm-gfx1151.zip','4937cc367866f8de6599954d1bbd7a299e7a08d17a488f98d24e556dfbb7e42a') if WIN else ('linux-x64-rocm-gfx1151.tar.gz','154b27051c365ef7e0c895ca521e528efff9d7ccbf47bd3d77d6678d4a8fcbaf')
    package=ROOT/('app-'+tag+'-'+suffix)
    download('https://github.com/unslothai/llama.cpp/releases/download/'+tag+'/'+package.name,package,digest)
    folder=ROOT/'hip'
    if WIN:
        with zipfile.ZipFile(package) as f: f.extractall(folder)
    else:
        with tarfile.open(package) as f: f.extractall(folder,filter='data')
    candidates=list(folder.rglob('llama-server.exe' if WIN else 'llama-server'))
    if not candidates: raise RuntimeError('no binary in package')
    binary=max(candidates,key=lambda f:f.stat().st_size).resolve()
    print('Server',binary.relative_to(ROOT),flush=True)
    libs=list(dict.fromkeys([str(binary.parent)]+[str(p.parent) for p in folder.rglob('*') if p.is_file() and ('.so' in p.name or p.suffix=='.dll')]))
    def run_env(arm):
        env=environment(arm)
        key='PATH' if WIN else 'LD_LIBRARY_PATH'
        env[key]=os.pathsep.join(libs+[env.get(key,'')]).strip(os.pathsep)
        env['LLAMA_SERVER_PATH']=str(binary)
        return env
    listing=subprocess.run([str(binary),'--list-devices','--verbosity','4'],capture_output=True,env=run_env('A'),timeout=60)
    text=(listing.stdout+listing.stderr).decode('utf-8','replace')
    print('HIP inventory',text[-1600:],flush=True)
    identity=text.lower()
    if WIN:
        cards=subprocess.run(['powershell.exe','-NoProfile','-Command','(Get-CimInstance Win32_VideoController).Name'],capture_output=True,timeout=25)
        identity+='\n'+cards.stdout.decode('utf8','replace').lower()
        print('Windows AMD devices', [line for line in identity.splitlines() if 'radeon' in line][:4],flush=True)
    if listing.returncode or 'rocm0:' not in text.lower() or not any(x in identity for x in ['gfx1151','8060s','8050s']):
        raise RuntimeError('real Strix Halo ROCm device not confirmed')
    model=ROOT/'granite-3.1-1b-a400m-instruct-Q4_K_M.gguf'
    download('https://huggingface.co/lmstudio-community/granite-3.1-1b-a400m-instruct-GGUF/resolve/20c8444f497d3470eb373d8978159d9e2acfc38f/'+model.name,model,'4cb8e715a6ceb16d402b897e3de825e5600f4a2b07b04891deae332b327e0071')
    rows=[]
    for arm in REVS:
        result=ROOT/(arm+'.json')
        proc=subprocess.run([sys.executable,'-u',str(HERE/'arm.py'),arm,str(model),str(result)],cwd=ROOT/arm,env=run_env(arm),timeout=300)
        if proc.returncode==0: rows.append(json.loads(result.read_text()))
    if len(rows)!=2: raise RuntimeError('native arms incomplete')
    a,b=rows
    print('NATIVE A/B (shared GPU, correctness only)',json.dumps(rows),flush=True)
    if a['mode']!=b['mode'] or a['sized']!=b['sized']: raise RuntimeError('APU planning changed')
    if a['past_share'] or b['past_share']: raise RuntimeError('host share cap crossed on an APU')
    if b['sized'] and b['exception']: raise RuntimeError('A real APU is treated as discrete for the pinning exception')
    if b['exception']: print('Gate true with EMPTY GPU rows. No sized device to which this exception can apply.')
    print('PASS two offloaded loads and six measured completions. No discrete-GPU performance claim.')

def simulate():
    rows=[]
    for arm in REVS:
        dest=ROOT/('out'+arm)
        env=environment(arm)
        env.update(HIP_VISIBLE_DEVICES='',ROCR_VISIBLE_DEVICES='')
        with open(ROOT/(arm+'-simulation.log'),'wb') as f:
            subprocess.run([sys.executable,str(HERE/'plans.py'),str(dest)],cwd=ROOT/arm,stdout=f,stderr=subprocess.STDOUT,env=env,check=True,timeout=180)
        rows.append(json.loads((dest/'plans.json').read_text()))
    compare(*rows)

def compare(a,b):
    print('SIMULATION ONLY. Qwen4-35B-A3B UD-Q4_K_XL + BF16 projector. Windows, torchless ROCm.')
    print('Columns: --load-mode, --moe-cache-mib, --cache-ram, --lazy-mode, -c, --parallel. null means omitted.')
    print('issue / roomy: RX 7900 GRE, 49069 MiB total RAM, 35205 / 40960 MiB available.')
    print('fallback: RX 7900 XTX, 40960 MiB total RAM, 32768 MiB available.')
    print('cram0: RX 7900 GRE, 32768 MiB total RAM, 28160 MiB available, cache_ram=0.')
    print('off: UNSLOTH_ROCM_MOE_PIN=off')
    for k in sorted(a): print(k,'A',json.dumps(a[k]),'B',json.dumps(b[k]),flush=True)
    if not (a['issue_default']==b['issue_default'] and a['roomy_default'][0] is None and b['roomy_default'][:2]==['none','auto']):
        raise RuntimeError('intended Windows comparison not demonstrated')
    for k in ('issue_off','roomy_off','fallback_off','off_cram0'):
        if a[k]!=b[k]: raise RuntimeError('opt-out changed '+k)
    lost=[]
    for k,off in [('fallback_default','fallback_off'),('default_cram0','off_cram0')]:
        if a[k][1]!='auto' or a[k]!=b[off]: raise RuntimeError('fallback preconditions invalid')
        if b[k][0] is None and b[k][1] is None: lost.append(k)
    if lost: raise AssertionError('Expert cache dropped on mmap fallback: '+', '.join(lost))
    print('PASS fallback retained')

if __name__=='__main__':
    {'setup':setup,'native':native,'simulate':simulate}[sys.argv[1]]()

