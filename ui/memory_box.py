"""A box with little memory around one program: a container on the runner's own files (docker), else a systemd scope of the user. The kernel itself then kills
what needs more. `python memory_box.py` tries both and says what works."""
import os, shutil, subprocess, sys, tempfile
from pathlib import Path
IMAGE = "ws49-host-files"


def kills():
    return int(next((x for x in open("/proc/vmstat") if x.startswith("oom_kill ")), "oom_kill 0").split()[1])


def run(*cmd, **k):
    try: return subprocess.run([str(c) for c in cmd], capture_output=True, text=True, timeout=k.pop("timeout", 120), **k)
    except (OSError, subprocess.TimeoutExpired) as e: return subprocess.CompletedProcess(cmd, 255, "", repr(e))


def image():
    """An image without files of its own but the links of a merged /usr and what /etc needs; the rest is mounted from the machine."""
    if run("docker", "image", "inspect", IMAGE).returncode == 0: return
    with tempfile.TemporaryDirectory() as d:
        r = Path(d)
        for x in "etc proc sys dev tmp usr opt var home run mnt root".split(): (r / x).mkdir()
        for x in ("bin", "sbin", "lib", "lib64", "lib32"):
            if os.path.islink(f"/{x}"): (r / x).symlink_to(f"usr/{x}")
        for x in ("passwd", "group", "nsswitch.conf", "ld.so.cache", "ld.so.conf", "ld.so.conf.d", "ssl", "ca-certificates", "fonts", "alternatives", "localtime", "protocols", "services", "OpenCL", "vulkan"):
            s = Path("/etc") / x
            try: shutil.copytree(s, r / "etc" / x, symlinks=True, ignore_dangling_symlinks=True, ignore=shutil.ignore_patterns("private")) if s.is_dir() else shutil.copy(s, r / "etc" / x)
            except (OSError, shutil.Error) as e: print("etc", x, str(e)[:120])
        p = subprocess.run(f"tar -C '{d}' -c . | docker import - {IMAGE}", shell=True, capture_output=True, text=True); print("image", p.returncode, p.stdout[-90:].strip(), p.stderr[-300:].strip(), flush=True)


def docker(limit, name, env, mount, cwd):
    gids = sorted({os.stat(d).st_gid for d in ["/dev/kfd", *map(str, Path("/dev/dri").glob("render*")), *map(str, Path("/dev/dri").glob("card*"))] if os.path.exists(d)})
    return ["docker", "run", "--rm", "--name", name, "--network", "host", "--user", f"{os.getuid()}:{os.getgid()}", *[x for g in gids for x in ("--group-add", str(g))],
            *[x for d in ("/dev/kfd", "/dev/dri") if os.path.exists(d) for x in ("--device", d)], "--memory", limit, "--memory-swap", limit,
            "--security-opt", "seccomp=unconfined", "--security-opt", "apparmor=unconfined", "--security-opt", "systempaths=unconfined",
            "-v", "/usr:/usr:ro", *(["-v", "/opt:/opt:ro"] if os.path.isdir("/opt") else []), "-v", f"{mount}:{mount}", "-w", str(cwd), *[x for k, v in env.items() for x in ("-e", f"{k}={v}")], IMAGE]


def scope(limit, name, env, mount, cwd):
    return ["systemd-run", "--user", "--scope", "-q", "--unit", name, "-p", f"MemoryMax={limit.upper()}", "-p", "MemorySwapMax=0", "-p", "OOMPolicy=continue"]  # without the last one systemd stops the whole box


def find(mount):
    """The first kind of box in which the kernel really kills a program for memory and its count goes up."""
    mount = str(mount); env = {"PATH": "/usr/bin:/bin", "HOME": mount}
    for kind in (scope, docker):
        if kind is docker:
            v = run("docker", "version", "--format", "{{.Server.Version}}"); print("docker", v.returncode, (v.stdout + v.stderr)[:200].strip(), flush=True)
            if v.returncode: continue
            image()
        a = kills(); p = run(*kind("300m", f"ws49-try-{os.getpid()}", env, mount, mount), "/usr/bin/bash", "-c", "/usr/bin/python3 -c 'b = bytearray(900 << 20)'; echo code $?; sleep 3; echo still here")
        n = kills() - a; print(kind.__name__, "code", p.returncode, "counted", n, repr(p.stdout[-80:]), repr(p.stderr[-300:]), flush=True)
        if "code 137" in p.stdout and "still here" in p.stdout and n > 0: return kind  # the program is dead, the box is not
    return None


if __name__ == "__main__":
    print(run("id").stdout.strip(), "|", run("uname", "-r").stdout.strip(), "|", run("free", "-g").stdout, "| bwrap", shutil.which("bwrap"), "| cgroup", open("/proc/self/cgroup").read().strip()[-200:], flush=True)
    k = find(Path(sys.argv[1]).resolve()); print("BOX", k.__name__ if k else "NONE", flush=True); sys.exit(0 if k else 1)
