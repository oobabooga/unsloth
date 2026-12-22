"""Measure the diff page: mount, DOM, heap, layers, tile memory, scroll cost. usage: bench.py URL label [k=v ...]"""
import asyncio,json,sys,statistics,os,subprocess,pathlib
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent))
from gpu_process_memory import gpu_process_mib
from playwright.async_api import async_playwright
url,label=sys.argv[1:3]; opt=dict(a.split("=",1) for a in sys.argv[3:])
dpr=float(opt.get("dpr",2)); W,H=int(opt.get("w",760)),int(opt.get("h",1000)); reps=int(opt.get("reps",3)); eng=opt.get("engine","chromium")
async def dump(cdp):
    ev=[]; cdp.on("Tracing.dataCollected",lambda p: ev.extend(p["value"])); done=asyncio.get_event_loop().create_future()
    cdp.once("Tracing.tracingComplete",lambda p: done.done() or done.set_result(1))
    await cdp.send("Tracing.start",{"traceConfig":{"includedCategories":["disabled-by-default-memory-infra"],"excludedCategories":["*"],"memoryDumpConfig":{"triggers":[]}},"transferMode":"ReportEvents"})
    await cdp.send("Tracing.requestMemoryDump",{"levelOfDetail":"detailed"}); await cdp.send("Tracing.end"); await done
    tot={}
    for e in ev:
        a=((e.get("args")or{}).get("dumps")or{}).get("allocators") or {}
        for k,v in a.items():
            s=(v.get("attrs")or{}).get("size")
            if not s: continue
            top=k.split("/")[0]+"/"+(k.split("/")[1] if "/" in k else "")
            if top in("cc/tile_memory","cc/resource_memory","gpu/shared_images","skia/gpu_resources","blink_gc/main","gpu/transfer_cache") and k.count("/")<=3:
                tot.setdefault(top,{})[(e["pid"],k)]=int(s["value"],16)
    out={}
    for top,d in tot.items():
        leaf={k:v for k,v in d.items() if not any(o!=k and o[0]==k[0] and o[1].startswith(k[1]+"/") for o in d)}
        out[top]=round(sum(leaf.values())/2**20,1)
    return out
async def one(p):
    b=await getattr(p,eng).launch(headless=True,channel=opt.get("channel"),args=["--ignore-gpu-blocklist","--enable-gpu-rasterization"]); c=await b.new_context(viewport={"width":W,"height":H},device_scale_factor=dpr); page=await c.new_page()
    errs=[]; page.on("pageerror",lambda e: errs.append(str(e)[:200]))
    await page.goto(url,wait_until="load"); await page.wait_for_function("()=>window.__layout!==undefined",timeout=120000); await page.wait_for_timeout(3500)
    r={"mount_ms":await page.evaluate("__mount"),"layout_ms":await page.evaluate("__layout")}
    cdp=await c.new_cdp_session(page) if eng=="chromium" else None
    r["renderer"]=await page.evaluate("""()=>{const g=document.createElement("canvas").getContext("webgl");const e=g&&g.getExtension("WEBGL_debug_renderer_info");const v=e?g.getParameter(e.UNMASKED_RENDERER_WEBGL):"none";g&&g.getExtension("WEBGL_lose_context")?.loseContext();return v}""")
    async def snap(tag):
        r[f"{tag}_nodes"]=await page.evaluate("document.getElementsByTagName('*').length")
        if cdp:
            await cdp.send("HeapProfiler.collectGarbage"); m={x["name"]:x["value"] for x in (await cdp.send("Performance.getMetrics"))["metrics"]}
            r[f"{tag}_heap_mb"]=round(m["JSHeapUsedSize"]/2**20,1)
            for k,v in (await dump(cdp)).items(): r[f"{tag}_{k}"]=v
            g=await asyncio.to_thread(gpu_process_mib)
            if g is not None: r[f"{tag}_gpu_process_mib"]=g
    if cdp: await cdp.send("Performance.enable")
    await snap("idle")
    m0={x["name"]:x["value"] for x in (await cdp.send("Performance.getMetrics"))["metrics"]} if cdp else {}
    fr=await page.evaluate("""async()=>{const s=document.getElementById('scroller');const f=[];let last=performance.now();const steps=240;
      for(let i=1;i<=steps;i++){s.scrollTop+=Number(new URLSearchParams(location.search).get('step')??300);await new Promise(r=>requestAnimationFrame(r));const n=performance.now();f.push(n-last);last=n}return f}""")
    fr.sort(); r["scroll_p50"]=round(fr[len(fr)//2],1); r["scroll_p95"]=round(fr[int(len(fr)*.95)],1); r["scroll_max"]=round(fr[-1],1); r["scroll_total"]=round(sum(fr))
    if cdp:
        m1={x["name"]:x["value"] for x in (await cdp.send("Performance.getMetrics"))["metrics"]}
        for k in("LayoutDuration","RecalcStyleDuration","ScriptDuration","TaskDuration"): r["scroll_"+k[:-8].lower()+"_ms"]=round((m1[k]-m0[k])*1000)
    await page.wait_for_timeout(1500); await snap("after")
    await page.screenshot(path=opt.get("shot",f"{label}.png")); r["errors"]=errs; await b.close(); return r
async def main():
    async with async_playwright() as p: rs=[await one(p) for _ in range(reps)]
    out={k:(statistics.median(r[k] for r in rs if k in r) if isinstance(rs[0][k],(int,float)) else rs[0][k]) for k in rs[0]}
    print(json.dumps({"label":label,**{k:round(v,1) if isinstance(v,float) else v for k,v in out.items()}}))
asyncio.run(main())
