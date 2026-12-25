"""srv.py run.py ARGS: Studio's server; the bytes main's key is made of go to $R27A_DUMP (one pickle per check), nothing of them kept alive."""
import marshal,os,pickle,runpy,sys,threading,time,itertools,types
D=os.environ['R27A_DUMP']
def patch(c):
    import hashlib
    real=c.fingerprint; n=itertools.count()
    class Rec:
        def __init__(self,b=b''): self.h=hashlib.sha256(); self.seq=[]; ALL.append(self.seq); b and self.update(b)
        def update(self,b): self.h.update(b); b=bytes(b); self.seq.append(b if len(b)<160 else (hashlib.sha256(b).hexdigest()[:16],b if len(b)<200000 else b[:200]))
        def hexdigest(self): return self.h.hexdigest()
        def digest(self): return self.h.digest()
    ALL=[]
    def fp(*a,**k):
        out={}; rd=c._code_digest; i=[0]; ALL.clear(); keep=c.hashlib
        def spy(code,h):
            b=marshal.dumps(code); i[0]+=1
            out[f'{i[0]}:{code.co_filename[-70:]}:{code.co_qualname} ']=(b,hashlib.sha256(marshal.dumps(code,1)).hexdigest()[:12]); return rd(code,h)
        c._code_digest=spy; c.hashlib=types.SimpleNamespace(sha256=Rec)
        try: f=real(*a,**k)
        finally: c._code_digest=rd; c.hashlib=keep
        pickle.dump((f,out,[t.name for t in threading.enumerate()],sorted(sys.modules),[list(x) for x in ALL]),open(f'{D}.{os.getpid()}.{next(n)}.pkl','wb')); return f
    c.fingerprint=fp; print('R27A spy on',c.__file__,flush=True)
import importlib.abc,importlib.machinery
class F(importlib.abc.MetaPathFinder):
    def find_spec(self,name,path,target=None):
        if name!='core.inference.diffusion_te_truncate_cache': return None
        sys.meta_path.remove(self); s=importlib.machinery.PathFinder.find_spec(name,path); ex=s.loader.exec_module
        def run(m): ex(m); patch(m)
        s.loader.exec_module=run; return s
sys.meta_path.insert(0,F()); sys.argv=sys.argv[1:]; sys.path.insert(0,os.getcwd()); runpy.run_path(sys.argv[0],run_name='__main__')
