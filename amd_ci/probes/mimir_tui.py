"""Mimir's own terminal page, driven through a pty: one user who types a message, waits for the end of the turn, and types the next one."""
import fcntl, glob, json, os, pty, re, select, signal, struct, subprocess, termios, threading, time


class Tui:
    def __init__(s, binary, cwd, env, idle, log=None):
        """idle() -> seconds since the program last had anything to do (requests and tools), or 0 while it works."""
        s.idle, s.out, s.dead = idle, b"", False; m, sl = pty.openpty(); fcntl.ioctl(sl, termios.TIOCSWINSZ, struct.pack("HHHH", 50, 160, 0, 0)); s.fd = m
        s.p = subprocess.Popen([binary, "--no-approve"], cwd=cwd, env=dict(env, TERM="xterm-256color", COLORTERM="truecolor"), stdin=sl, stdout=sl, stderr=sl, start_new_session=True, preexec_fn=lambda: fcntl.ioctl(0, termios.TIOCSCTTY, 0)); os.close(sl)
        threading.Thread(target=s.read, daemon=True).start()

    def read(s):
        while True:
            try: d = os.read(s.fd, 65536)
            except OSError: s.dead = True; return
            if not d: s.dead = True; return
            s.out = (s.out + d)[-400000:]
            for q, a in ((b"\x1b[6n", b"\x1b[1;1R"), (b"\x1b[c", b"\x1b[?62;22c"), (b"\x1b[?u", b"\x1b[?0u"), (b"\x1b]11;?", b"\x1b]11;rgb:0000/0000/0000\x1b\\"), (b"\x1b]10;?", b"\x1b]10;rgb:ffff/ffff/ffff\x1b\\")):
                if q in d: os.write(s.fd, a)

    def type(s, text): os.write(s.fd, b"\x1b[200~" + text.encode() + b"\x1b[201~"); time.sleep(0.6); os.write(s.fd, b"\r")

    def ask(s, text, started, limit, quiet):
        """started() -> number of requests so far. Returns why the wait ended."""
        n, t0 = started(), time.time(); s.type(text)
        while started() == n:
            if s.dead or time.time() - t0 > 25: return "no request"
            time.sleep(0.1)
        while time.time() - t0 < limit:
            if s.dead: return "program ended"
            if s.idle() > quiet(): return "done"
            time.sleep(0.2)
        os.write(s.fd, b"\x1b"); time.sleep(1.5); return "limit"

    def close(s):
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try: os.killpg(s.p.pid, sig)
            except OSError: break
            time.sleep(1)
        s.p.wait()
        try: os.close(s.fd)
        except OSError: pass
