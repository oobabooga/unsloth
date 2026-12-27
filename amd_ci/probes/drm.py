import argparse,json,os,re,shutil,subprocess
from pathlib import Path
import torch

p=argparse.ArgumentParser()
p.add_argument('--state')
p.add_argument('--checkout',type=Path)
p.add_argument('--out',type=Path)
a=p.parse_args()
root=Path(os.environ['AMD_CI_WORK'])/'drm'
root.mkdir(exist_ok=True)
src=(a.checkout/'studio/src-tauri/src/linux_webkit.rs').read_text()
env=dict(os.environ,CARGO_HOME=str(root/'cargo'),CARGO_BUILD_JOBS='2')
env['PATH']=str(root/'cargo/bin')+':'+env['PATH']
if not shutil.which('cargo',path=env['PATH']) or subprocess.run(['cargo','--version'],env=env).returncode:
    env['RUSTUP_HOME']=str(root/'rustup')
    subprocess.run(['curl','-fsSL','https://sh.rustup.rs','-o',str(root/'rust.sh')],check=True)
    subprocess.run(['sh',str(root/'rust.sh'),'-y','--profile','minimal','--no-modify-path'],env=env,check=True)
if (root/'rustup').is_dir(): env['RUSTUP_HOME']=str(root/'rustup')
code=src[:src.index('const GST_DISABLE_GL_SINK')].replace('use crate::gpu_rendering::GpuRendering;','')
code+=src[src.index('fn hardware_gl_available'):src.index('/// TextureMapper')]
if 'enum SingleGpu' in src:
    code+='#[derive(Debug)]\n'+re.search(r'enum SingleGpu \{.*?\n\}',src,re.S)[0]
    call='single_gpu_host'
else:
    call='single_amd_gpu_host'
code+="""
fn main() {
    let host=Path::new(DRM_CLASS_DIR);
    let dev=Path::new(DEV_DIR);
    for software in [false,true] {
        let lookup = |k:&str| if software && k=="LIBGL_ALWAYS_SOFTWARE" {Some(OsString::from("1"))} else {std::env::var_os(k)};
        println!("{:?}",CALL(lookup,dev,host,&EGL_VENDOR_DIRS.map(Path::new)));
    }
}
""".replace('CALL',call)
(root/'src').mkdir(exist_ok=True)
(root/'src/main.rs').write_text(code)
(root/'Cargo.toml').write_text('[package]\nname="drmcheck"\nversion="0.1.0"\nedition="2021"\n[dependencies]\nlibc="0.2"\nserde_json="1"\n')
nodes=sorted((p.name,(p/'device/driver').resolve().name,os.access('/dev/dri/'+p.name,os.R_OK|os.W_OK)) for p in Path('/sys/class/drm').glob('renderD*'))
env['RUSTFLAGS']='-Awarnings'
plans=subprocess.check_output(['cargo','run','--quiet'],cwd=root,env=env,text=True).splitlines()
gpu=torch.cuda.get_device_properties(0)
obs=dict(nodes=nodes,plans=plans,source=call,arch=gpu.gcnArchName,checksum=torch.arange(64,device='cuda').sum().item())
a.out.write_text(json.dumps(obs))
