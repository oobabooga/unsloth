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
server,url=am.serve_app(a.checkout/'.playwright-cli/long-thread-production')
import re
from collections import Counter


def resident(cdp):
    gpu, = [int(p['id']) for p in cdp.send('SystemInfo.getProcessInfo')['processInfo'] if p['type'].lower()=='gpu']
    ps=r"""
    $rows = (Get-Counter -Counter '\GPU Process Memory(*)\Dedicated Usage','\GPU Process Memory(*)\Shared Usage' -ErrorAction SilentlyContinue).CounterSamples
    $rows = @($rows | Where-Object { $_.InstanceName -like 'pid_PIDHERE_*' })
    if (!$rows.Count) { throw 'GPU Process Memory unavailable for Edge GPU PID' }
    $d = ($rows | Where-Object { $_.Path -like '*\Dedicated Usage' } | Measure-Object -Property CookedValue -Sum).Sum
    $s = ($rows | Where-Object { $_.Path -like '*\Shared Usage' } | Measure-Object -Property CookedValue -Sum).Sum
    if (($null -eq $d) -or ($null -eq $s) -or ($d + $s -le 0)) { throw 'GPU Process Memory counters missing' }
    @{clients=$rows.Count; dedicated=$d/1MB; shared=$s/1MB} | ConvertTo-Json -Compress
    """.replace("PIDHERE",str(gpu))
    return json.loads(subprocess.check_output(['powershell.exe','-NoProfile','-NonInteractive','-Command',ps],text=True,timeout=30))

def one(pw,name):
    flags=['--enable-gpu','--ignore-gpu-blocklist']
    b=pw.chromium.launch(channel='msedge',args=flags,headless=True)
    try:
        cdp=b.new_browser_cdp_session()
        gpu=cdp.send("SystemInfo.getInfo")["gpu"]
        r=dict(version=b.version,mode=name,renderer=gpu['auxAttributes'].get('glRenderer'),compositor=gpu['featureStatus']['gpu_compositing'],raster=gpu['featureStatus']['rasterization'])
        assert ('AMD' in r['renderer'] or 'Radeon' in r['renderer']) and r['compositor']=='enabled',r
        new_context=b.new_context
        b.new_context=lambda **kw:new_context(device_scale_factor=2,**kw)
        mode=next(m for m in am.app_modes() if m["name"]==name+"+wallpaper")
        x=am.Page(b,url,40,mode,am.settings_tabs())
        assert x.page.evaluate(am.DESKTOP_FRAME)
        r.update(dpr=x.page.evaluate("devicePixelRatio"),applied=x.page.evaluate(am.APPLIED))
        print(name,r['renderer'],r['applied']['glass'],flush=True)
        assert r['dpr']==2
        def capture(label):
            x.page.wait_for_timeout(1000)
            r[label]=resident(cdp)
            if not r[label]['clients']:
                print('Missing counters',r['renderer'],[(p['type'],p['id']) for p in cdp.send("SystemInfo.getProcessInfo")['processInfo']],flush=True)
                raise RuntimeError('No readable WDDM counters for this browser')
        capture('idle')
        for i,area in enumerate(('settings','search_chats','settings','search_chats')):
            spec=am.AREAS[area]
            x.reset()
            assert x.act(spec['open']) and x.wait(spec['ready'],0)
            capture(f'open{i}')
            assert x.act(spec['close']) and x.wait(spec['gone'],1)
            capture(f'close{i}')
            assert x.page.evaluate('window.__gateOverlays()')==0
        x.page.wait_for_timeout(4000)
        capture('settled')
        assert not x.errors,x.errors
        x.close()
        return r
    finally:
        b.close()

try:
    data=dict(state=a.state,readings=[])
    with sync_playwright() as pw:
        for mode in ('SSSSGGSSGGS' if a.state=='base' else 'SGGSSGGS' if a.state=='head' else 'SG'):
            r=one(pw,"solid" if mode=="S" else "liquid-3d")
            print(a.state,r['mode'],r['idle'],r['settled'],flush=True)
            data['readings'].append(r)
    a.out.write_text(json.dumps(data))
finally:
    server.shutdown()
