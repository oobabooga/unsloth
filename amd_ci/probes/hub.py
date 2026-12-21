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
        for mode in am.app_modes():
            if mode['name']!='default': continue
            x=am.Page(b,url,3,mode,am.settings_tabs())
            p=x.page
            c=x.ctx.new_cdp_session(p)

            import re
            from urllib.parse import urlparse
            seen=[]
            def feed(route):
                seen.append(urlparse(route.request.url).path)
                route.fulfill(status=503, json={'error':'Server unavailable'},headers={'Access-Control-Allow-Origin':'*'})
            p.route(re.compile('https://[^/]+/api/(models|datasets)'),feed)
            p.evaluate("window.catalogs=[]")
            def go(route):
                p.evaluate("route=>{history.pushState({},'', '/'+route);dispatchEvent(new PopStateEvent('popstate'))}",route)
            for i in range(12):
                prev=len(seen)
                go('hub')
                p.wait_for_function("()=>document.querySelector('[data-tour=hub-catalog]')?.getClientRects().length")
                p.evaluate("()=>{catalogs.push(new WeakRef(document.querySelector('.hub-page')))}")
                p.wait_for_function("()=>document.querySelector('[data-sonner-toast] [data-button]')!=null",timeout=8000)
                if i==0:
                    print('error',p.locator('[data-sonner-toast]').first.inner_text(),seen,flush=True)
                    n=len(seen)
                    p.locator('[data-sonner-toast]').get_by_text("Retry",exact=True).first.click()
                    p.get_by_text('Retrying…',exact=True).first.wait_for(timeout=5000)
                    p.wait_for_timeout(900)
                    assert len(seen)>n
                p.evaluate("()=>window.__gateFrames(5)")
                go('chat')
                p.wait_for_function("()=>document.querySelector('.aui-composer-input')?.getClientRects().length")
                if i%6==5:
                    c.send('HeapProfiler.collectGarbage')
                    print('alive',p.evaluate("catalogs.filter(x=>!!x.deref()).length"),len(seen),flush=True)
            p.wait_for_timeout(7500)
            c.send('HeapProfiler.collectGarbage')
            data.update(alive=p.evaluate("catalogs.filter(x=>!!x.deref()).length"),requests=len(seen),errors=x.errors)
            print('final' ,p.evaluate("catalogs.filter(x=>!!x.deref()).length"),len(seen),flush=True)
            x.close()
        b.close()
    print(json.dumps(data))
    a.out.write_text(json.dumps(data),encoding="utf-8")
finally:
    server.shutdown()
