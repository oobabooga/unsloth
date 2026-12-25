"""starts.py N OUT NAME=MODEL ... : N real Studio server starts per tree (base / head alternating, one home each); each loads every model once."""
import json,os,secrets,signal,socket,subprocess,sys,time
from pathlib import Path
W=Path('.').resolve(); sys.path.insert(0,str(Path(__file__).parent)); from studio_client import StudioClient
N=int(sys.argv[1]); O=Path(sys.argv[2]).resolve(); O.mkdir(parents=True,exist_ok=True); M=[a.split('=',1) for a in sys.argv[3:]]
PW='r27a-'+secrets.token_hex(8); rows=[]
for i in range(N):
  for arm,tree in [(a,Path(os.environ.get('R27A_'+a.upper()) or W/('wt_r27a_base' if a=='base' else 'wt_r27a_head'))) for a in os.environ.get('R27A_ARMS','base,head').split(',')]:
    home=O/f'home_{arm}'; (home/'tmp').mkdir(parents=True,exist_ok=True); lp=O/f'server_{arm}_{i}.log'
    with socket.socket() as s: s.bind(('127.0.0.1',0)); port=s.getsockname()[1]
    e={k:v for k,v in os.environ.items() if 'TOKEN' not in k and 'API_KEY' not in k and k!='VIRTUAL_ENV'}
    e.update(PYTHONPATH=str(tree/'studio/backend'),UNSLOTH_STUDIO_HOME=str(home),HOME=str(home),TMPDIR=str(home/'tmp'),XDG_CACHE_HOME=str(home/'cache'),HF_HUB_OFFLINE='1',PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1',UNSLOTH_DISABLE_AUTO_UPDATES='1',R27A_DUMP=str(O/f'dump_{arm}_{i}'),**({} if os.environ.get('R27A_GPU') else {'CUDA_VISIBLE_DEVICES':''}))
    if i==0: e['UNSLOTH_STUDIO_PASSWORD']=PW
    p=subprocess.Popen([sys.executable,*([str(Path(__file__).parent/'srv.py')] if os.environ.get('R27A_SPY') else []),'run.py','--api-only','--host','127.0.0.1','--port',str(port)],cwd=tree/'studio/backend',env=e,stdout=open(lp,'w'),stderr=subprocess.STDOUT,**({'creationflags':subprocess.CREATE_NEW_PROCESS_GROUP} if os.name=='nt' else {'start_new_session':True}))
    try:
        c=StudioClient(f'http://127.0.0.1:{port}',username='unsloth',password=PW,timeout=600)
        for _ in range(400):
            assert p.poll() is None,'server gone'
            try: c.health(); break
            except Exception: time.sleep(.5)
        c.login()
        for name,m in M:
            before=len(lp.read_text(encoding='utf-8',errors='replace')); err=None; t=time.time()
            try: c.images_load(model_path=m.split('|')[0],**({'gguf_filename':m.split('|')[1]} if '|' in m else {}),timeout=1800,poll=.2)
            except Exception as ex: err=repr(getattr(ex,'detail',ex))[:300]
            if not err and os.environ.get('R27A_GEN'):
                try: c.images_generate('a cat',width=256,height=256,seed=1,steps=2,timeout=600)
                except Exception as ex: err='GEN '+repr(getattr(ex,'detail',ex))[:300]
            T=lp.read_text(encoding='utf-8',errors='replace')[before:]
            f=home/'cache/diffusion_te_truncate.json'; n=len(json.loads(f.read_text(encoding='utf-8'))) if f.exists() else 0
            r=dict(arm=arm,start=i,model=name,hit='verdict reused from the cache' in T,ran='probe-verified unread' in T or 'has no dead tail' in T,entries=n,load_s=round(time.time()-t,2),err=err); rows.append(r); print(r,flush=True)
    except Exception as ex: print(arm,i,'FAILED',repr(ex)[:300],lp.read_text(encoding='utf-8',errors='replace')[-800:].replace(PW,'*'),flush=True)
    finally:
        try:
            if os.name=='nt': subprocess.run(['taskkill','/PID',str(p.pid),'/T','/F'],capture_output=True)
            else: os.killpg(p.pid,signal.SIGTERM)
            p.wait(40)
        except Exception:
            try: os.killpg(p.pid,signal.SIGKILL)
            except Exception: pass
(O/'rows.json').write_text(json.dumps(rows))
for arm in('base','head'):
  for name,_ in M:
    q=[r for r in rows if r['arm']==arm and r['model']==name and r['ran']]
    print('SUM',arm,name,'checks reached',len(q),'of',N,'| from the store',sum(r['hit'] for r in q),'| later starts that checked again',sum(not r['hit'] for r in q if r['start']>0))
