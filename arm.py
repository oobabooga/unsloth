"""One isolated, torchless backend import and a bounded real HIP inference smoke."""
import os, sys, json, time, subprocess, socket, statistics, re, urllib.request, urllib.error
from pathlib import Path
import psutil
import gguf
sys.path.insert(0,str(Path('studio/backend').resolve()))
from core.inference import llama_cpp as L
from core.inference.llama_cpp import LlamaCppBackend as B

def plan(model,binary):
    props=gguf.GGUFReader(str(model))
    experts=[int(v.parts[v.data[0]][0]) for k,v in props.fields.items() if k.endswith('.expert_count')]
    if not experts or experts[0]<2: raise RuntimeError('not MoE')
    backend=object.__new__(B)
    backend._n_experts=experts[0]
    components=sorted(B._installed_ggml_backends(binary))
    found=B._find_llama_server_binary()
    if not found or not os.path.samefile(binary,found) or not B._llama_server_runs_on_rocm(): raise RuntimeError('backend did not select HIP server')
    gpus=B._get_gpu_memory(binary,for_llama_server=True)
    unified=sorted(B._rocm_unified_memory_gpu_ids())
    rule=backend._rocm_moe_pin_ignores_share(gpus)
    os.environ['UNSLOTH_ROCM_MOE_PIN']='off'
    off=backend._rocm_moe_pin_ignores_share(gpus)
    del os.environ['UNSLOTH_ROCM_MOE_PIN']
    if off: raise RuntimeError('pin opt-out ignored')
    print('Native torchless probe',components,'experts',experts[0],'GPU memory rows',gpus,'unified IDs',unified,'exception',rule,'opt-out',off,flush=True)
    # A small fit decision on real rows, not an automatic large-model spill.
    fit=dict(model_size=model.stat().st_size,gpus=gpus,avail_mib=backend._available_system_memory_mib())
    pinned=backend._pinned_load_mode_keeps(fit,512*1024*1024,announce=False)
    mode='none' if pinned else 'auto'
    return dict(sized=bool(gpus),exception=rule,mode=mode,past_share=bool(backend._rocm_pin_past_share))

def smoke(arm,model,result):
    binary=os.environ['LLAMA_SERVER_PATH']
    row=plan(model,binary)
    print('APU',arm,'small-model fit',row,flush=True)
    with socket.socket() as s:
        s.bind(('127.0.0.1',0))
        port=s.getsockname()[1]
    url='http://127.0.0.1:'+str(port)
    args=[binary,'-m',str(model),'--host','127.0.0.1','--port',str(port),'-ngl','99','--n-cpu-moe','4','-c','1024','--parallel','1','--threads','4','--verbosity','5']
    if row['mode']=='none': args+=['--load-mode','none']
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    log=Path('server.log')
    print('Real inference',arm,'Granite 3.1 1B A400M Q4_K_M, 4 CPU MoE layers, shared GPU, ctx=1024',flush=True)
    rates=[]
    rss=[]
    def read_log():
        return log.read_bytes().decode('utf-8','replace')
    with log.open('wb') as fp:
        proc=subprocess.Popen(args,stdout=fp,stderr=subprocess.STDOUT)
        try:
            monitor=psutil.Process(proc.pid)
            for _ in range(160):
                if proc.poll() is not None: raise RuntimeError('server exit '+str(proc.returncode))
                try:
                    with opener.open(url+'/health',timeout=1) as response:
                        if response.status==200: break
                except (OSError,urllib.error.URLError): pass
                time.sleep(.5)
            else: raise RuntimeError('health timeout')
            evidence=[line[:220] for line in read_log().splitlines() if re.search(r'offloaded [1-9]|ROCm\d+.*model buffer size|using device ROCm|n_expert\s+=|CPU.*model buffer size|gfx1151',line,re.I)]
            print('Final offload evidence',evidence[-6:],flush=True)
            buffers=[float(x) for x in re.findall(r'ROCm\d+\s+model buffer size\s*=\s*([\d.]+)\s*MiB',read_log(),re.I)]
            print('ROCm model buffer allocations in MiB',buffers,flush=True)
            if not buffers or buffers[-1]<=0: raise RuntimeError('no positive final GPU model buffer')
            row['rocm_model_MiB']=buffers[-1]
            if not re.search(r'offloaded [1-9]\d*(?:/\d+)? layers to GPU|ROCm\d+.*model buffer size\s*=\s*[1-9]',read_log(),re.I):
                raise RuntimeError('no GPU offload')
            if not re.search(r'ROCm\d+|gfx1151',read_log(),re.I): raise RuntimeError('no ROCm device')
            for i in range(4):
                payload=json.dumps(dict(prompt='Count the numbers from '+str(10*i+1)+' to 100 in order. Answer:',n_predict=32,temperature=0,seed=420,ignore_eos=True,cache_prompt=False,stream=False)).encode()
                req=urllib.request.Request(url+'/completion',data=payload,headers={'Content-Type':'application/json'})
                with opener.open(req,timeout=40) as resp: answer=json.load(resp)
                timings=answer['timings']
                if timings['predicted_n']!=32 or not answer.get('content','').strip() or timings['predicted_per_second']<=0: raise RuntimeError('completion failed')
                rss.append(round(monitor.memory_info().rss/1048576,1))
                if i: rates.append(round(timings['predicted_per_second'],2))
            if proc.poll() is not None: raise RuntimeError('server exited during test')
        except Exception:
            print('Driver details', [line[:190] for line in read_log().splitlines() if re.search(r'ROCm|[Oo]ffload|gfx1151|buffer size',line)][:14])
            print(read_log()[-1100:])
            raise
        finally:
            if proc.poll() is None:
                proc.terminate()
                try: proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=10)
    row.update(arm=arm,decode_tps=rates,median=statistics.median(rates),server_RSS_MiB=rss)
    print('SMOKE',json.dumps(row),flush=True)
    result.write_text(json.dumps(row))

if __name__=='__main__': smoke(sys.argv[1],Path(sys.argv[2]),Path(sys.argv[3]))

