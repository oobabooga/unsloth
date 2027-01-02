"""pkill / killall for a trial: the same choice, but only among programs that run inside this chat's folder, so a chat cannot end the test itself"""
import os, re, signal, sys
root = os.environ.get("PK_ROOT") or os.getcwd(); a = sys.argv[1:]; full = any(re.fullmatch(r"-[a-zA-Z]*f[a-zA-Z]*", x) for x in a) or "--full" in a; pat = [x for x in a if not x.startswith("-")]; sig = signal.SIGKILL if any(x in ("-9", "-KILL", "-SIGKILL") for x in a) else signal.SIGTERM; hit = 0
for p in os.listdir("/proc"):
    if not p.isdigit() or int(p) in (os.getpid(), os.getppid()): continue
    try:
        if not os.path.realpath(f"/proc/{p}/cwd").startswith(os.path.realpath(root)): continue
        name = open(f"/proc/{p}/comm").read().strip(); line = open(f"/proc/{p}/cmdline").read().replace("\0", " ")
        if pat and any(re.search(x, line if full else name) for x in pat): os.kill(int(p), sig); hit += 1
    except (OSError, re.error): pass
sys.exit(0 if hit else 1)
