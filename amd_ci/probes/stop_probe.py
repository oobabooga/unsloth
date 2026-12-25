"""Studio A/B over HTTP: stop, regenerate and two chats at once with a transformers model."""
import http.client, json, os, signal, socket, subprocess, sys, threading, time, urllib.request, uuid
from pathlib import Path

MODEL = os.environ.get("AB_MODEL", "unsloth/DeepSeek-R1-Distill-Qwen-7B")
CTX = int(os.environ.get("AB_CTX", "32768"))
PREFILL_S = float(os.environ.get("AB_PREFILL_S", "24"))
PW = "Stop-ab-pass-1234"
T0 = time.time()
STOP = os.environ.get("AB_STOP", "direct")


def log(*a):
    print(f"[{time.time() - T0:7.1f}]", *a, flush=True)


def call(url, payload=None, token=None, timeout=60, method=None):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data, method=method or ("POST" if data is not None else "GET"))
    req.add_header("Content-Type", "application/json")
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read() or b"{}")
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"{url} {e.code}: {e.read()[:600]!r}") from None


class Chat:
    """One streamed reply on its own thread; stop() does what the Stop button does."""

    def __init__(self, base, token, prompt, max_tokens, **extra):
        self.base, self.token, self.cancel_id = base, token, uuid.uuid4().hex
        self.body = {"model": MODEL, "messages": [{"role": "user", "content": prompt}], "stream": True,
                     "max_tokens": max_tokens, "temperature": 0.0, "cancel_id": self.cancel_id, **extra}
        self.text, self.finish, self.error, self.usage = "", None, None, None
        self.first_event = self.first_text = self.end = None
        self.deltas = 0
        self.stopped = False
        self.t0 = time.monotonic()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        try:
            conn = http.client.HTTPConnection("127.0.0.1", int(self.base.rsplit(":", 1)[1]), timeout=900)
            conn.connect()
            self.sock = conn.sock
            conn.request("POST", "/api/inference/chat/completions", json.dumps(self.body).encode(),
                         {"Content-Type": "application/json", "Authorization": f"Bearer {self.token}"})
            resp = conn.getresponse()
            if resp.status != 200:
                raise RuntimeError(f"{resp.status} {resp.read()[:400]!r}")
            for raw in resp:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                line = line[5:].strip()
                if line == "[DONE]":
                    break
                now = time.monotonic() - self.t0
                event = json.loads(line)
                if event.get("error"):
                    self.error = json.dumps(event["error"])[:400]
                self.usage = event.get("usage") or self.usage
                for choice in event.get("choices") or ():
                    delta = choice.get("delta") or {}
                    piece = (delta.get("reasoning_content") or "") + (delta.get("content") or "")
                    if self.first_event is None and piece:
                        self.first_event = now
                    self.text += piece
                    self.deltas += bool(piece)
                    if self.first_text is None and self.text.replace("<think>", "").strip():
                        self.first_text = now
                    self.finish = choice.get("finish_reason") or self.finish
        except Exception as exc:
            if not self.stopped:
                self.error = f"{type(exc).__name__}: {exc}"
        self.end = time.monotonic() - self.t0

    def stop(self, how=None):
        """button: a saved chat's Stop (the server is told). direct: a temporary or image chat's (told, and the
        page drops the stream). drop: an API client that hangs up."""
        how, self.stopped, n = how or STOP, True, None
        if how != "drop":
            n = call(f"{self.base}/api/inference/cancel", {"cancel_id": self.cancel_id}, self.token).get("cancelled")
        if how != "button":
            try:
                self.sock.shutdown(socket.SHUT_RDWR)
            except OSError:  # the server closed it first
                pass
        return n

    def wait(self, timeout=900):
        self.thread.join(timeout)
        return self

    def brief(self):
        r = lambda v: None if v is None else round(v, 2)
        return {"first_event_s": r(self.first_event), "first_text_s": r(self.first_text), "end_s": r(self.end),
                "deltas": self.deltas, "finish": self.finish, "error": self.error, "chars": len(self.text)}


SHORT = "List the first eight prime numbers and add them up."
OTHER = "Name three rivers in Europe and one fact on each."
STORY = "Write a long story about a lighthouse keeper who repairs clocks."
FILLER = "The harbour log for day {i} notes wind from the north, {i} crates of tea and two repaired lamps.\n"


def long_prompt(lines):
    return "".join(FILLER.format(i=i) for i in range(lines)) + "\nWhich goods does the log mention? Answer briefly."


def end_tree(proc):
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True)
        proc.wait(60)
        return
    os.killpg(proc.pid, signal.SIGTERM)
    try:
        proc.wait(60)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)


def installed(name):
    """(command, home, port) of an installed Studio, for cloud_pool --studio-both-sides."""
    home, port = Path(os.environ[f"STUDIO_{name}_INSTALL_HOME"]), {"BASE": 8911, "HEAD": 8912}[name]
    exe = next(c for c in (home / "bin" / "unsloth", *home.glob(".venv*/bin/unsloth"), *home.glob("*/bin/unsloth"),
                           Path(os.environ[f"STUDIO_{name}_PYTHON"]).parent / "unsloth") if c.exists())
    return [str(exe), "studio", "-p", str(port)], home, port


def run_arm(name, out, argv, home, port, lines_file, short_run=False):
    base = f"http://127.0.0.1:{port}"
    slog = open(out / f"server_{name}.log", "w", encoding="utf-8")
    proc = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=slog,
                            stderr=subprocess.STDOUT, start_new_session=True,
                            env={**os.environ, "UNSLOTH_STUDIO_HOME": str(home), "PYTHONIOENCODING": "utf-8"})
    res = {"sha": os.environ.get(f"STUDIO_{name}_SHA"), "texts": {}, "steps": {}}
    try:
        deadline = time.time() + 420
        while True:
            try:
                call(f"{base}/api/health", timeout=3)
                break
            except Exception:
                if time.time() > deadline or proc.poll() is not None:
                    raise RuntimeError(f"no health, rc={proc.poll()}")
                time.sleep(2)
        boot = home / "auth" / ".bootstrap_password"
        old = boot.read_text().strip() if boot.exists() else PW
        tok = call(f"{base}/api/auth/login", {"username": "unsloth", "password": old})["access_token"]
        if old != PW:
            tok = call(f"{base}/api/auth/change-password", {"current_password": old, "new_password": PW},
                       tok)["access_token"]
        t = time.monotonic()
        loaded = call(f"{base}/api/inference/load", {"model_path": MODEL, "max_seq_length": CTX, "load_in_4bit": os.environ.get("AB_4BIT", "0") == "1"},
                      tok, timeout=1500)
        if not loaded.get("model"):
            raise RuntimeError(f"load: {json.dumps(loaded)[:900]}")
        res["load_s"], res["loaded"] = round(time.monotonic() - t, 1), {k: loaded.get(k) for k in (
            "status", "model", "is_gguf", "engine", "context_length", "supports_reasoning")}
        log(name, "loaded", res["loaded"], res["load_s"])

        def chat(prompt, n, **kw):
            return Chat(base, tok, prompt, n, **kw)

        def note(step, **parts):
            res["steps"][step] = {k: (v.brief() if isinstance(v, Chat) else v) for k, v in parts.items()}
            log(name, step, json.dumps(res["steps"][step]))
            (out / f"result_{name}.json").write_text(json.dumps(res, indent=1))

        def keep(key, c):
            res["texts"][key] = c.text
            return c

        chat("Hi", 8).wait()
        short = keep("short", chat(SHORT, 64).wait())
        other = keep("other", chat(OTHER, 64).wait())
        story = keep("story", chat(STORY, 120).wait())
        keep("seeded", chat(OTHER, 64, temperature=0.8, top_p=0.95, seed=7).wait())
        note("whole_replies", short=short, other=other, story=story)

        a = chat(STORY, 900)
        while a.deltas < 12 and a.thread.is_alive():
            time.sleep(0.05)
        t = time.monotonic()
        n = a.stop()
        a.wait(60)
        b = chat(SHORT, 64).wait()
        note("stop_mid_reply", cancelled=n, stop_to_end_s=round(time.monotonic() - t, 2), stopped=a, next=b,
             next_same=b.text == short.text)

        if lines_file.exists():
            lines = int(lines_file.read_text())
        else:
            lines = 150
            while True:
                chat(long_prompt(lines), 8).wait()
                ref = chat(long_prompt(lines), 48).wait()
                log(name, "prefill probe", lines, ref.brief())
                if ref.error or ref.first_text >= PREFILL_S or lines >= 1000:
                    break
                lines = min(1000, int(lines * min(2.0, max(1.2, (PREFILL_S * 1.1) / ref.first_text))))
            lines_file.write_text(str(lines))
        ref = keep("long", chat(long_prompt(lines), 48).wait())
        note("long_ref", lines=lines, reply=ref, usage=ref.usage)

        def stopped_long(how=None, after=2.0):
            c = chat(long_prompt(lines), 500)
            time.sleep(after)
            return c, c.stop(how)

        # Compare mode sends both sides at once: the second waits in the worker while both are stopped.
        for i in range(2):
            pair = {"use_adapter": False}
            x = chat(STORY, 900, **pair)
            while x.deltas < 6 and x.thread.is_alive():
                time.sleep(0.05)
            y = chat(long_prompt(lines), 500, **pair)
            time.sleep(1.5)
            x.stop("direct"), y.stop("direct")
            z = chat(SHORT, 64, **(pair if i else {})).wait()
            note(f"compare_stopped_behind_running_{i}", x=x.wait(90), y=y.wait(90), next=z, next_same=z.text == short.text)
        # Stop pressed right after Send.
        for ms in (0, 15, 60):
            a = chat(long_prompt(lines), 500)
            time.sleep(ms / 1000)
            a.stop("button")
            b = chat(SHORT, 64).wait()
            note(f"stop_right_after_send_{ms}ms", stopped=a.wait(90), next=b, next_same=b.text == short.text)
        if short_run or os.environ.get("AB_NARROW"):
            return res

        for i in ("button", "direct", "drop", "direct_2"):
            a, n = stopped_long(i.split("_")[0])
            b = chat(SHORT, 64).wait()
            a.wait(60)
            note(f"stop_in_prompt_{i}", cancelled=n, stopped=a, next=b, next_same=b.text == short.text)
        a, _ = stopped_long()
        b = chat(long_prompt(lines), 48).wait()
        a.wait(60)
        note("regenerate_after_stop_in_prompt", stopped=a, again=b, same=b.text == ref.text)

        a, _ = stopped_long()
        m = chat(OTHER, 400)
        time.sleep(14)
        m.stop()
        b = chat(SHORT, 64).wait()
        a.wait(60), m.wait(60)
        note("two_stopped_then_third", stopped=a, second=m, third=b, third_same=b.text == short.text)

        x, y = chat(SHORT, 64), chat(OTHER, 64)
        x.wait(), y.wait()
        note("two_chats", x=x, y=y, same=[x.text == short.text, y.text == other.text])

        for mode, extra in (("", {}), ("compare_", {"use_adapter": False})):
            if extra:
                x, y = chat(SHORT, 64, **extra), chat(OTHER, 64, **extra)
                x.wait(), y.wait()
                note("compare_two", x=x, y=y, same=[x.text == short.text, y.text == other.text])
            x = chat(STORY, 900, **extra)
            while x.deltas < 12 and x.thread.is_alive():
                time.sleep(0.05)
            y = chat(SHORT, 64, **extra)
            time.sleep(1)
            x.stop()
            y.wait(), x.wait(60)
            note(mode + "two_chats_stop_running", x=x, y=y, other_whole=y.text == short.text)
            x = chat(STORY, 120, **extra)
            while x.deltas < 6 and x.thread.is_alive():
                time.sleep(0.05)
            y = chat(SHORT, 64, **extra)
            time.sleep(1)
            y.stop()
            x.wait(), y.wait(120)
            z = chat(SHORT, 64, **extra).wait()
            note(mode + "two_chats_stop_waiting", x=x, y=y, z=z, other_whole=x.text == story.text,
                 after_same=z.text == short.text)

        a, _ = stopped_long()
        t = time.monotonic()
        un = call(f"{base}/api/inference/unload", {"model_path": MODEL, "force_cancel_active": True}, tok, timeout=300)
        note("unload_after_stop", unload_s=round(time.monotonic() - t, 2), status=un.get("status"), stopped=a.wait(60))
    except Exception as exc:
        res["fatal"] = f"{type(exc).__name__}: {exc}"
        log(name, "FATAL", res["fatal"])
    finally:
        (out / f"result_{name}.json").write_text(json.dumps(res, indent=1))
        end_tree(proc)
        slog.close()
        tail = (out / f"server_{name}.log").read_text(encoding="utf-8", errors="replace")
        (out / f"server_{name}.log").write_text(tail[-400000:], encoding="utf-8")
        if "fatal" in res:
            print(tail[-5000:].encode("ascii", "replace").decode(), flush=True)
    return res


def main():
    out = Path("ab_out")
    out.mkdir(exist_ok=True)
    print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout, flush=True)
    arms = {}
    for name in os.environ.get("AB_ARMS", "BASE,HEAD").split(","):
        arms[name] = run_arm(name, out, *installed(name), out / "lines.txt")
        time.sleep(5)
    if len(arms) == 2:
        b, h = arms["BASE"], arms["HEAD"]
        log("texts equal base/head:", {k: b["texts"][k] == h["texts"].get(k) for k in b["texts"]})
        for step in b["steps"]:
            log("BASE", step, json.dumps(b["steps"][step]))
            log("HEAD", step, json.dumps(h["steps"].get(step)))
    print("AB_DONE", {k: v.get("fatal") for k, v in arms.items()}, flush=True)
    sys.exit(1 if any(v.get("fatal") for v in arms.values()) else 0)


def probe():
    """One state of the AMD CI differential: this checkout's server on the job's Studio venv."""
    import argparse
    ap = argparse.ArgumentParser()
    for flag in ("--state", "--checkout", "--out"):
        ap.add_argument(flag, required=True)
    a = ap.parse_args()
    out = Path(a.out).resolve().parent
    if os.environ.get("RUNNER_TEMP"):
        os.environ["HF_HOME"] = str(Path(os.environ["RUNNER_TEMP"]) / "stop-hf")
    home = Path(os.environ["UNSLOTH_STUDIO_HOME"])
    argv = [sys.executable, str(Path(a.checkout) / "studio" / "backend" / "run.py"), "--port", "8913", "--api-only"]
    res = run_arm(a.state, out, argv, home, 8913, out / "lines.txt", short_run=a.state not in ("base", "head"))
    Path(a.out).write_text(json.dumps(res, indent=1), encoding="utf-8")
    sys.exit(1 if "fatal" in res else 0)


if __name__ == "__main__":
    probe() if "--state" in sys.argv else main()
