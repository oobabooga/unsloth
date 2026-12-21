import argparse, json, os, shutil, subprocess, sys
from pathlib import Path

p=argparse.ArgumentParser()
p.add_argument('--state')
p.add_argument('--checkout',type=Path)
p.add_argument('--out',type=Path)
a=p.parse_args()
win=os.name=='nt'
front=a.checkout/'studio/frontend'
if 'LOCAL_DIST' not in os.environ:
    subprocess.run([sys.executable,'-m','pip','install','-q','playwright'], check=True)
    if not win:
        subprocess.run([sys.executable,'-m','playwright','install','chromium'], check=True)
    subprocess.run([shutil.which("npm"),"ci","--no-audit","--no-fund"],cwd=front,check=True)
    subprocess.run([shutil.which("npx"),"vite","build","--config","vite.long-thread.config.ts"],cwd=front,check=True,stdout=subprocess.DEVNULL)
sys.path.insert(0,str(a.checkout/'tests/studio'))
import _area_matrix as am
from playwright.sync_api import sync_playwright

am._SpaHandler.extensions_map.update({".js":"text/javascript",".css":"text/css",".mjs":"text/javascript"})
am.http.server.ThreadingHTTPServer.request_queue_size=512
server,url=am.serve_app(front/'dist' if 'LOCAL_DIST' in os.environ else a.checkout/'.playwright-cli/long-thread-production')
data={'state':a.state,'modes':{},'sha':subprocess.check_output(['git','rev-parse','HEAD'],cwd=a.checkout,text=True).strip()}
try:
    with sync_playwright() as pw:
        args=['--enable-gpu','--ignore-gpu-blocklist'] if 'LOCAL_DIST' not in os.environ else ['--disable-gpu']
        if not win and 'LOCAL_DIST' not in os.environ:
            args.extend(['--use-angle=vulkan','--enable-features=Vulkan'])
        b=pw.chromium.launch(channel='msedge' if win else 'chromium',args=args,headless=True)
        gpu=b.new_browser_cdp_session().send('SystemInfo.getInfo')['gpu']
        data.update(version=b.version,renderer=gpu['auxAttributes'].get('glRenderer'),devices=gpu['devices'],compositor=gpu['featureStatus'].get('gpu_compositing'),raster=gpu['featureStatus'].get('rasterization'))
        create=b.new_context
        def context(**kwargs):
            ctx=create(**kwargs)
            ctx.add_init_script("""(()=>{
              const set=window.setInterval,clear=window.clearInterval,active=new Set;
              window.polls=active;
              window.setInterval=(fn,d,...args)=>{const id=set(fn,d,...args);if(d===300)active.add(id);return id};
              window.clearInterval=id=>{active.delete(id);clear(id)};
            })()""")
            return ctx
        b.new_context=context
        for mode in am.app_modes():
            if mode['name'] not in ('default','liquid-3d+desktop-frame','liquid-3d+wallpaper'): continue
            print("loading",mode["name"],data["renderer"],flush=True)
            try:
                x=am.Page(b,url,40,mode,am.settings_tabs())
            except Exception:
                for context in b.contexts:
                    for page in context.pages:
                        print(page.url, page.locator("body").inner_text()[:450],page.locator("[data-role]").count(),flush=True)
                        print([str(e)[:190] for e in page.page_errors()][:6],flush=True)
                        print([m.text[:190] for m in page.console_messages() if m.type=="error"][:8],flush=True)
                raise
            r={'cycles':[],'applied':x.applied,'errors':x.errors}
            data['modes'][mode['name']]=r
            r['polls']=x.page.evaluate("""()=>{
                const sizes=[polls.size];
                for(let i=0;i<50;i++)for(const hidden of [true,false]){
                  Object.defineProperty(document,'hidden',{configurable:true,value:hidden});
                  document.dispatchEvent(new Event('visibilitychange'));sizes.push(polls.size)
                }
                delete document.hidden;
                return sizes;
            }""")
            r['baked']=x.page.locator('[data-baked]').count()
            for name in ('settings','search_chats','model_picker')*3:
                spec=am.AREAS[name]
                x.reset()
                opened=x.act(spec['open']) and x.wait(spec['ready'],0)
                x.page.wait_for_timeout(450)
                closed=x.act(spec['close']) and x.wait(spec['gone'],1)
                x.page.wait_for_timeout(350)
                r['cycles'].append([name,opened,closed,x.page.evaluate('window.__gateOverlays()')])
            x.close()
        b.close()
    print(json.dumps(data))
    a.out.write_text(json.dumps(data),encoding="utf-8")
finally:
    server.shutdown()
