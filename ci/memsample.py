# memsample.py <out.csv> <label_file>: unified-memory sampler (GTT + VRAM carve-out + RSS of the native workers)
import glob, os, sys, time
out, label_file = sys.argv[1], sys.argv[2]
def rd(p):
    try:
        return int(open(p).read().split()[0])
    except Exception:
        return 0
cards = [d for d in glob.glob("/sys/class/drm/card*/device") if os.path.exists(d + "/mem_info_gtt_used")]
WATCH = ("sd-server", "sd-cli", "llama-server", "llama-bench", "run.py")
with open(out, "w") as f:
    f.write("t,label,gtt_used_mib,vram_used_mib,rss_sd_mib,rss_llama_mib,rss_studio_mib,memavail_mib\n")
    while True:
        try:
            label = open(label_file).read().strip() or "idle"
        except Exception:
            label = "idle"
        gtt = sum(rd(c + "/mem_info_gtt_used") for c in cards) >> 20
        vram = sum(rd(c + "/mem_info_vram_used") for c in cards) >> 20
        rss = {"sd": 0, "llama": 0, "studio": 0}
        for p in glob.glob("/proc/[0-9]*"):
            try:
                cmd = open(p + "/cmdline", "rb").read().split(b"\0")
                exe = os.path.basename(cmd[0].decode(errors="replace"))
                line = b" ".join(cmd).decode(errors="replace")
                kb = 0
                for l in open(p + "/status"):
                    if l.startswith("VmRSS:"):
                        kb = int(l.split()[1]); break
                if exe.startswith("sd-"):
                    rss["sd"] += kb
                    tag = f"{os.environ.get('CMDLINE_DIR', '/tmp')}/{exe}-{os.path.basename(p)}.cmdline"
                    if not os.path.exists(tag):
                        open(tag, "wb").write(b"\0".join(cmd))
                        try:
                            open(tag[:-8] + ".environ", "wb").write(open(p + "/environ", "rb").read())
                        except Exception:
                            pass
                elif exe.startswith("llama-"):
                    rss["llama"] += kb
                    tag = f"{os.environ.get('CMDLINE_DIR', '/tmp')}/{exe}-{os.path.basename(p)}.cmdline"
                    if not os.path.exists(tag):
                        open(tag, "wb").write(b"\0".join(cmd))
                elif "run.py" in line and "python" in exe:
                    rss["studio"] += kb
            except Exception:
                pass
        avail = 0
        for l in open("/proc/meminfo"):
            if l.startswith("MemAvailable:"):
                avail = int(l.split()[1]) >> 10
        f.write(f"{time.time():.2f},{label},{gtt},{vram},{rss['sd']>>10},{rss['llama']>>10},{rss['studio']>>10},{avail}\n")
        f.flush()
        time.sleep(0.5)
