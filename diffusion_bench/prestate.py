"""State of the PC before a cell, the same for every program: a short card anchor, the file cache emptied, then the files this start reads put into it ("ram"),
left on the disk ("disk"), or the cache filled until no page is free ("full"). Everything here is outside the timed spans."""
import atexit, glob, json, os, subprocess, sys, threading, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
ANCHOR = ("import json,time,torch\na=torch.randn(4096,4096,device='cuda',dtype=torch.bfloat16);r=[]\n"
          "for i in range(45):\n torch.cuda.synchronize();t=time.perf_counter();b=a@a;torch.cuda.synchronize();r.append(time.perf_counter()-t)\n"
          "r=sorted(r[15:]);print('ANCHOR '+json.dumps({'matmul4096_ms':round(r[15]*1e3,3),'min_ms':round(r[0]*1e3,3)}))")


def tool(cmd, *args) -> dict:
    try:
        p = subprocess.run([sys.executable, str(HERE / "coldmem" / "coldmem.py"), cmd, *map(str, args)], capture_output = True, text = True, timeout = 900)
        line = next((x for x in p.stdout.splitlines() if x.startswith("COLDMEM ")), None)
        return json.loads(line[8:]) if line else {"cmd": cmd, "error": (p.stderr or p.stdout)[-400:]}
    except Exception as exc:  # noqa: BLE001 - recorded, read from the record
        return {"cmd": cmd, "error": repr(exc)[:300]}


def anchor() -> dict:
    try:
        p = subprocess.run([sys.executable, "-c", ANCHOR], capture_output = True, text = True, timeout = 180)
        line = next((x for x in p.stdout.splitlines() if x.startswith("ANCHOR ")), None)
        return json.loads(line[7:]) if line else {"error": p.stderr[-300:]}
    except Exception as exc:  # noqa: BLE001
        return {"error": repr(exc)[:200]}


def cell_files(opts: dict) -> list:
    """The large files this start reads: options.files, options.pre_files (patterns below the Hub cache), the program's own stored files."""
    hub = Path(os.environ.get("HF_HUB_CACHE") or Path(os.environ.get("HF_HOME") or Path.home() / ".cache" / "huggingface") / "hub")
    c = [v for v in (opts.get("files") or {}).values() if isinstance(v, str)]
    for q in opts.get("pre_files") or []:
        c += glob.glob(str(hub / q), recursive = True)
    if opts.get("pre_home") and opts.get("studio_home"):
        c += glob.glob(str(Path(opts["studio_home"]) / "**" / "*"), recursive = True)
    return sorted({os.path.realpath(f) for f in c if os.path.isfile(f) and os.path.getsize(f) > 50 << 20})


def read(files: list) -> dict:
    t, it, lock, tot = time.perf_counter(), iter(files), threading.Lock(), [0]

    def rd():
        b = bytearray(8 << 20)
        while True:
            with lock:
                p = next(it, None)
            if p is None:
                return
            with open(p, "rb", buffering = 0) as f:
                while (n := f.readinto(b)):
                    tot[0] += n
    th = [threading.Thread(target = rd) for _ in range(4)]
    [x.start() for x in th]
    [x.join() for x in th]
    return {"files": [[os.path.basename(f), round(os.path.getsize(f) / 2**30, 2)] for f in files], "gib": round(tot[0] / 2**30, 2), "s": round(time.perf_counter() - t, 1)}


def meminfo() -> dict:
    """Linux: free and cached pages in GiB."""
    try:
        v = {k.strip(): int(x.split()[0]) / 2**20 for k, x in (ln.split(":") for ln in open("/proc/meminfo"))}
        b = [ln.split() for ln in open("/proc/buddyinfo")]
        return {"memfree_gib": round(v["MemFree"], 1), "available_gib": round(v["MemAvailable"], 1), "cached_gib": round(v["Cached"], 1),
                "free_in_2m_gib": round(sum(int(n) * 2**i * 4 / 2**20 for ln in b for i, n in enumerate(ln[4:]) if i >= 9), 1)}
    except Exception as exc:  # noqa: BLE001
        return {"error": repr(exc)[:200]}


def linux_sampler(out) -> None:
    f = open(Path(out) / "meminfo.log", "w", buffering = 1)

    def go():
        while True:
            m = meminfo()
            f.write(f"{time.time():.1f} {m.get('memfree_gib')} {m.get('cached_gib')} {m.get('available_gib')}\n")
            time.sleep(5)
    threading.Thread(target = go, daemon = True).start()


def sampler(out) -> None:
    if not sys.platform.startswith("win"):
        return linux_sampler(out)
    q = [r"\Processor(_Total)\% Processor Time", r"\Processor Information(_Total)\% Processor Performance", r"\Process(MsMpEng)\% Processor Time",
         r"\Memory\Available MBytes", r"\Memory\Free & Zero Page List Bytes", r"\Memory\Standby Cache Normal Priority Bytes",
         r"\PhysicalDisk(_Total)\Disk Read Bytes/sec", r"\PhysicalDisk(_Total)\Disk Write Bytes/sec", r"\GPU Adapter Memory(*)\Shared Usage"]
    try:
        p = subprocess.Popen(["typeperf", *q, "-si", "5", "-sc", "400"], stdout = open(Path(out) / "typeperf.log", "w"), stderr = subprocess.STDOUT)
        atexit.register(p.kill)
    except Exception as exc:  # noqa: BLE001
        print("typeperf: " + repr(exc)[:200], flush = True)


def run(opts: dict, out) -> dict:
    if opts.get("head_only") and "base" in Path(out).resolve().parts:
        raise RuntimeError("only for the changed tree")
    mode, got = opts["pre_state"], {"mode": opts["pre_state"], "anchor": anchor()}
    files = cell_files(opts)
    if mode == "full":
        got["fill"] = tool("fill", Path(os.environ.get("AMD_CI_WORK") or out) / "junk", 112, *files)
    else:
        got["purge"] = tool("purge")
        if mode == "ram":
            got["read"] = read(files)
    if opts.get("studio_home"):  # which files the page's reading ahead would take (written by the start before)
        for f in glob.glob(str(Path(opts["studio_home"]) / "**" / "page_read_ahead" / "*.json"), recursive = True):
            print("READAHEAD " + Path(f).read_text(encoding = "utf-8")[:3000], flush = True)
    if opts.get("chat_probe"):
        be = Path(os.environ["DIFFUSION_BENCH_STUDIO_SRC"]) / "studio" / "backend" if os.environ.get("DIFFUSION_BENCH_STUDIO_SRC") else next(Path(x) for x in [*sys.path, *os.environ.get("PYTHONPATH", "").split(os.pathsep)] if x and (Path(x) / "utils" / "torch_warmup.py").is_file())
        subprocess.run([sys.executable, str(HERE / "chatprobe.py"), str(be), str(Path(out) / "chatprobe.log")], timeout = 1200)
    if opts.get("micro"):  # plain PyTorch in new processes
        rows, big = [], [f for f in files if os.path.getsize(f) > 1 << 30]
        for v in opts["micro"]:
            p = subprocess.run([sys.executable, str(HERE / "upload.py"), v, *big], capture_output = True, text = True, timeout = 300)
            rows.append(p.stdout + p.stderr[-600:])
        (Path(out) / "micro.log").write_text("\n".join(rows), encoding = "utf-8")
    got["n_files"] = len(files)
    got["state"] = tool("state") if sys.platform.startswith("win") else meminfo()
    sampler(out)
    print("PRESTATE " + json.dumps(got), flush = True)
    return got
