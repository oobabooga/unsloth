"""Run everything under one fresh job directory, clean only that directory."""
import os, shutil, subprocess, sys, tempfile, re
from pathlib import Path
base=Path(os.environ['RUNNER_TEMP']).resolve()
here=Path(__file__).resolve().parent
action=sys.argv[1]
if action=='setup':
    root=Path(tempfile.mkdtemp(prefix='p24183-',dir=base))
    with open(os.environ['GITHUB_ENV'],'a',encoding='utf-8') as out: print('PROBE_ROOT='+str(root),file=out)
else:
    root=Path(os.environ['PROBE_ROOT']).resolve()
if root.parent!=base or not re.fullmatch(r'p24183-[a-z0-9_]{8}',root.name): raise RuntimeError('unexpected test directory')
if action=='cleanup':
    # Git pack indexes have the Windows read-only file attribute.
    def readonly_retry(fn,name,info):
        path=Path(name)
        if not (os.name=='nt' and isinstance(info[1],PermissionError) and
                path.is_file() and not path.is_symlink() and root in path.resolve().parents):
            raise info[1]
        import stat
        if not (path.stat().st_file_attributes & stat.FILE_ATTRIBUTE_READONLY):
            raise info[1]
        path.chmod(stat.S_IWRITE)
        fn(name)
    shutil.rmtree(root,onerror=readonly_retry)
    if root.exists(): raise RuntimeError('probe directory still exists')
    print('Removed isolated per-job probe directory')
    sys.exit(0)
os.chdir(root)
os.environ.update(TMPDIR=str(root),TEMP=str(root),TMP=str(root),UV_CACHE_DIR=str(root/'u'),UV_PYTHON_INSTALL_DIR=str(root/'python'),UV_NO_CONFIG='1',PIP_DISABLE_PIP_VERSION_CHECK='1')
python=root/'v'/('Scripts/python.exe' if os.name=='nt' else 'bin/python')
if action=='setup':
    uv=shutil.which('uv')
    if not uv:
        subprocess.run([sys.executable,'-m','pip','install','--no-cache-dir','--only-binary=:all:','--target',str(root/'tools'),'--index-url','https://pypi.org/simple','uv==0.13.5'],check=True)
        uv=str(next((root/'tools').rglob('uv.exe' if os.name=='nt' else 'bin/uv')))
    subprocess.run([uv,'venv','--python','3.12',str(root/'v')],check=True)
    subprocess.run([uv,'pip','install','--quiet','--python',str(python),'--index-url','https://pypi.org/simple','--only-binary',':all:','-r',str(here/'requirements.txt')],check=True)
sys.exit(subprocess.call([str(python),'-u',str(here/'runner.py'),action]))

