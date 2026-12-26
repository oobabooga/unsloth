#!/usr/bin/env python3
"""Real DiffusionGemma GGUF through this checkout's shim: ordinary chat, then with injected decode failures above 3000 tokens."""
import argparse, glob, json, os, re, signal, socket, subprocess, sys, tarfile, threading, time, urllib.request, urllib.error
from pathlib import Path
TAG="b13683-mix-5be9c23"
say=lambda *x: print(*x,flush=True)
def sh(c): return subprocess.run(c,shell=True,capture_output=True,text=True)
def used():
    t=0
    for n in ("vram","gtt"):
        for f in glob.glob(f"/sys/class/drm/card*/device/mem_info_{n}_used"): t+=int(open(f).read())
    return t>>20
def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--state"); ap.add_argument("--checkout"); ap.add_argument("--out",type=Path); a=ap.parse_args(); a.out=a.out.resolve()
    work=a.out.parent.parent.parent/"dgwork"; work.mkdir(exist_ok=True)
    r=sh(f"{sys.executable} -m pip install -q fastapi uvicorn huggingface_hub"); say("pip",r.returncode,r.stderr[-300:])
    if not (work/"app").exists():
        urllib.request.urlretrieve(f"https://github.com/unslothai/llama.cpp/releases/download/{TAG}/app-{TAG}-linux-x64-rocm-gfx1151.tar.gz",work/"app.tgz")
        tarfile.open(work/"app.tgz").extractall(work/"app_tmp"); os.rename(work/"app_tmp",work/"app")
    binp=glob.glob(str(work/"app/**/llama-diffusion-gemma-visual-server"),recursive=True)[0]; say(binp)
    from huggingface_hub import hf_hub_download
    t=time.time(); gguf=hf_hub_download("unsloth/diffusiongemma-26B-A4B-it-GGUF","diffusiongemma-26B-A4B-it-Q4_K_M.gguf",local_dir=str(work/"model")); say("download",round(time.time()-t))
    open(work/"inj.c","w").write(r'''
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
struct batch { int32_t n; void *a,*b,*c,*d,*e,*f; };
int32_t llama_decode(void *ctx, struct batch b) {
  static int32_t (*real)(void*, struct batch); static uint32_t (*nctx)(void*);
  if (!real) { real = dlsym(RTLD_NEXT, "llama_decode"); nctx = dlsym(RTLD_DEFAULT, "llama_n_ctx"); }
  if (nctx(ctx) > 3000) { fprintf(stderr, "INJECTED decode failure n_ctx=%u\n", nctx(ctx)); return -3; }
  return real(ctx, b);
}''')
    r=sh(f"gcc -shared -fPIC -O1 -o {work}/inj.so {work}/inj.c -ldl"); say("inj",r.returncode,r.stderr[:300])
    base=used(); out={}
    def arm(name,inject):
        s=socket.socket(); s.bind(("127.0.0.1",0)); port=s.getsockname()[1]; s.close()
        env=dict(os.environ,UNSLOTH_IS_PRESENT="1",DG_VISUAL_BIN=binp)
        if inject: env["LD_PRELOAD"]=str(work/"inj.so")
        logp=str(a.out.parent/f"{a.state}_{name}.log"); lf=open(logp,"w")
        p=subprocess.Popen([sys.executable,"-m","unsloth_zoo.diffusion_studio.shim","--gguf",gguf,"--gpu","0","--port",str(port),"--maxtok","4096"],env=env,stdout=lf,stderr=subprocess.STDOUT)
        t0=time.time()
        while p.poll() is None and time.time()-t0<900:
            try: urllib.request.urlopen(f"http://127.0.0.1:{port}/health",timeout=2); break
            except Exception: time.sleep(1)
        res={"load_s":round(time.time()-t0,1)}; peak=[0]; most=[0]; on=[True]
        def watch():
            while on[0]:
                peak[0]=max(peak[0],used()); n=0
                for d in glob.glob("/proc/[0-9]*/stat"):
                    try:
                        x=open(d).read(); n+= x.split("(")[1].startswith("llama-diffusion") and x.rsplit(")",1)[1].split()[0]!="Z"
                    except (OSError,IndexError): pass
                most[0]=max(most[0],n); time.sleep(.2)
        threading.Thread(target=watch,daemon=True).start()
        def ask(t,stream=True,cut=False):
            r=urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",json.dumps({"messages":[{"role":"user","content":t}],"stream":stream,"max_tokens":256,"seed":3407}).encode(),{"Content-Type":"application/json"})
            t1=time.time()
            try: f=urllib.request.urlopen(r,timeout=900)
            except urllib.error.HTTPError as e: return [f"HTTP {e.code} {e.read().decode()[:300]}",round(time.time()-t1,1)]
            if cut:
                for _ in range(6): f.readline()
                f.close(); return ["(disconnected)",round(time.time()-t1,1)]
            b=f.read().decode()
            if not stream: return [json.loads(b)["choices"][0]["message"]["content"],round(time.time()-t1,1)]
            o=""
            for l in b.splitlines():
                if l.startswith("data: {"):
                    j=json.loads(l[6:]); o+="".join(c["delta"].get("content","") for c in j["choices"] if "type" not in j)
            return [o,round(time.time()-t1,1)]
        Q=["What is the capital of France? One short sentence.","Name three primary colours, comma separated."]
        try:
            res["q"]=[ask(Q[0]),ask(Q[1]),ask(Q[0],stream=False)]
            res["cut"]=ask("Write a short poem about the sea.",cut=True); res["after_cut"]=ask(Q[1])
            res["long"]=ask("word "*6000); res["after_long"]=[ask(Q[0])] if inject else [ask(Q[0]),ask(Q[1])]
        except Exception as e: res["error"]=repr(e)
        on[0]=False; p.send_signal(signal.SIGTERM)
        try: p.wait(60)
        except subprocess.TimeoutExpired: p.kill(); res["killed"]=True
        time.sleep(4); log=open(logp).read()
        res.update(peak_mib=peak[0],servers_at_once=most[0],spawns=re.findall(r"context: MAXTOK=(\d+)",log),injected=log.count("INJECTED"),gpu_lines=[l[:160] for l in log.splitlines() if "ROCm0" in l or "offloaded" in l][:6],left_mib=used()-base,left_procs=sh("pgrep -c -f '[l]lama-diffusion-gemma-visual'").stdout.strip())
        out[name]=res; say(name,json.dumps(res,ensure_ascii=False,indent=1)); a.out.write_text(json.dumps(out,indent=1),encoding="utf-8")
        if res.get("error"): say(log[-3000:])
    arm("ok",False); arm("inj",True)
    return 0
if __name__=="__main__": sys.exit(main())
