"""FastFlowLM 1.0.18 speech on the NPU, straight on `flm serve`: Qwen3-ASR, Qwen3-TTS, clone, and chat + ASR + TTS in one server.
env: FLM (path to the flm wrapper), FLM_MODEL_PATH, OUT, WAV (jfk.wav)."""

import base64
import io
import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
import wave
from pathlib import Path

FLM = os.environ["FLM"]
OUT = Path(os.environ["OUT"])
OUT.mkdir(parents = True, exist_ok = True)
WAV = Path(os.environ["WAV"])
PORT = 18951
ASR, VOICE, CLONE, CHAT = "qwen3-asr:1.7b", "qwen3-tts:1.7b-customvoice", "qwen3-tts:1.7b-base", "qwen3.5:4b"
JFK = "And so, my fellow Americans, ask not what your country can do for you, ask what you can do for your country."
VOICES = ("vivian", "serena", "uncle_fu", "dylan", "eric", "ryan", "aiden", "ono_anna", "sohee")
LINE = "The train to Boston leaves at nine fifteen, so please bring your ticket and a warm coat."
PARAGRAPH = ("The lighthouse stood at the end of a long stone pier. Every evening the keeper climbed the stairs, cleaned the glass, "
             "and lit the lamp before the first ships came in. On clear nights he could see the town across the bay. On stormy "
             "nights he could see nothing at all, and he listened to the waves instead. ")


def log(*a):
    print(time.strftime("%H:%M:%S"), "[speech]", *a, flush = True)


def record(**row):
    with open(OUT / "speech.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")


def http(method, path, body = None, timeout = 900, raw = None, ctype = "application/json"):
    data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data, {"Content-Type": ctype}, method = method)
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout = timeout) as r:
            got = r.read()
            return {"ok": True, "status": r.status, "secs": time.time() - t0, "bytes": got, "headers": dict(r.headers)}
    except urllib.error.HTTPError as e:
        return {"ok": False, "status": e.code, "secs": time.time() - t0, "bytes": e.read()[:1500], "headers": {}}
    except Exception as e:
        return {"ok": False, "status": None, "secs": time.time() - t0, "bytes": repr(e).encode()[:800], "headers": {}}


def flm(*args, timeout = 3600):
    p = subprocess.run([FLM, *args], capture_output = True, text = True, timeout = timeout,
                       env = dict(os.environ, FLM_DISABLE_UPDATE_CHECK = "1"))
    return p.returncode, (p.stdout + p.stderr)[-1500:]


class Serve:
    def __init__(self, *args):
        self.args = args

    def __enter__(self):
        self.log = open(OUT / f"serve-{uuid.uuid4().hex[:6]}.log", "w")
        self.p = subprocess.Popen([FLM, "serve", *self.args, "--port", str(PORT), "--host", "127.0.0.1"], stdout = self.log,
                                  stderr = subprocess.STDOUT, env = dict(os.environ, FLM_DISABLE_UPDATE_CHECK = "1"))
        t0 = time.time()
        while time.time() - t0 < 600 and self.p.poll() is None:
            if http("GET", "/v1/models", timeout = 5)["ok"]:
                secs = round(time.time() - t0, 1)
                log("serve up", self.args, secs)
                record(test = "serve_up", args = self.args, ok = True, secs = secs)
                return self
            time.sleep(0.5)
        record(test = "serve_up", args = self.args, ok = False, exit = self.p.poll())
        raise RuntimeError(f"flm serve {self.args} did not come up, exit {self.p.poll()}")

    def __exit__(self, *exc):
        self.p.terminate()
        try:
            self.p.wait(30)
        except subprocess.TimeoutExpired:
            self.p.kill()
        self.log.close()
        time.sleep(3)

    def rss_mib(self):
        total = {}
        for d in Path("/proc").iterdir():
            try:
                if d.name.isdigit() and "flm" in (d / "comm").read_text():
                    for l in (d / "status").read_text().splitlines():
                        if l.startswith(("RssAnon", "RssFile", "RssShmem", "VmRSS")):
                            k, v = l.split(":")
                            total[k] = total.get(k, 0) + int(v.split()[0]) // 1024
            except OSError:
                pass
        return total


def words(s):
    return re.findall(r"[a-z0-9']+", s.lower())


def wer(said, heard):
    a, b = words(said), words(heard)
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (x != y))
    return round(row[-1] / max(1, len(a)), 3)


def seconds(data):
    with wave.open(io.BytesIO(data)) as w:
        return w.getnframes() / w.getframerate()


def transcribe(data, **fields):
    b = uuid.uuid4().hex
    parts = [f"--{b}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode() for k, v in {"model": ASR, **fields}.items()]
    parts += [f"--{b}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\nContent-Type: audio/wav\r\n\r\n".encode() + data + b"\r\n",
              f"--{b}--\r\n".encode()]
    r = http("POST", "/v1/audio/transcriptions", raw = b"".join(parts), ctype = f"multipart/form-data; boundary={b}")
    try:
        r["json"] = json.loads(r["bytes"])
    except ValueError:
        r["json"] = {}
    r["text"] = r["json"].get("text", "") if isinstance(r["json"], dict) else ""
    return r


def speak(name, text, model, **fields):
    """One spoken clip, saved, timed, and read back by the ASR model."""
    r = http("POST", "/v1/audio/speech", {"model": model, "input": text, **fields})
    if not r["ok"] or not r["bytes"].startswith(b"RIFF"):
        record(test = "tts", name = name, model = model, ok = False, status = r["status"], detail = r["bytes"][:400].decode("utf-8", "replace"))
        log("TTS", name, "FAIL", r["status"], r["bytes"][:200])
        return None
    (OUT / f"{name}.wav").write_bytes(r["bytes"])
    dur = seconds(r["bytes"])
    back = transcribe(r["bytes"])
    row = dict(test = "tts", name = name, model = model, ok = True, secs = round(r["secs"], 2), speech_s = round(dur, 2),
               realtime = round(dur / r["secs"], 2), wer = wer(text, back["text"]), heard = back["text"][:300],
               ended = r["headers"].get("X-FLM-Audio-Ended"))
    record(**row)
    log("TTS", name, row)
    return r["bytes"]


def first_audio(name, text, model, **fields):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/audio/speech",
                                 json.dumps({"model": model, "input": text, "stream_format": "sse", **fields}).encode(),
                                 {"Content-Type": "application/json"}, method = "POST")
    t0, first, pcm = time.time(), None, 0
    with urllib.request.urlopen(req, timeout = 600) as r:
        for line in r:
            if line.startswith(b"data:") and b"speech.audio.delta" in line:
                first = first or time.time() - t0
                pcm += len(base64.b64decode(json.loads(line[5:])["audio"]))
    row = dict(test = "tts_first_audio", name = name, ok = first is not None, first_audio_s = round(first or -1, 3),
               total_s = round(time.time() - t0, 2), speech_s = round(pcm / 48000, 2))
    record(**row)
    log("FIRST AUDIO", row)
    return first


def chat(prompt, max_tokens = 120):
    """Streamed: seconds to the first token and to the end of the first sentence, and the reply."""
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", json.dumps({
        "model": CHAT, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens, "temperature": 0, "stream": True,
        "chat_template_kwargs": {"enable_thinking": False}, "enable_thinking": False}).encode(), {"Content-Type": "application/json"})
    t0, first, sentence, text = time.time(), None, None, ""
    with urllib.request.urlopen(req, timeout = 600) as r:
        for line in r:
            if not line.startswith(b"data:") or b"[DONE]" in line:
                continue
            delta = ((json.loads(line[5:]).get("choices") or [{}])[0].get("delta") or {}).get("content") or ""
            if delta:
                first = first or time.time() - t0
                text += delta
                if sentence is None and re.search(r"[.!?](\s|$)", text):
                    sentence = time.time() - t0
    return {"first_token_s": round(first or -1, 3), "first_sentence_s": round(sentence or time.time() - t0, 3),
            "total_s": round(time.time() - t0, 2), "text": text}


def listen_and_speak():
    with Serve(VOICE, "-a", ASR) as s:
        record(test = "models", ok = True, body = http("GET", "/v1/models")["bytes"].decode("utf-8", "replace")[:3000])
        jfk = WAV.read_bytes()
        for i in range(3):
            r = transcribe(jfk)
            record(test = "asr_jfk", rep = i, ok = r["ok"], secs = round(r["secs"], 3), audio_s = round(seconds(jfk), 2), wer = wer(JFK, r["text"]), text = r["text"])
            log("ASR jfk", i, round(r["secs"], 2), r["text"][:160])
        for fmt in ("verbose_json", "srt", "text"):
            r = transcribe(jfk, response_format = fmt)
            record(test = "asr_format", format = fmt, ok = r["ok"], body = r["bytes"][:500].decode("utf-8", "replace"))
        r = transcribe(b"not audio")
        record(test = "asr_bad_audio", ok = r["status"] == 400, status = r["status"], body = r["bytes"][:300].decode("utf-8", "replace"))
        speak("warmup", "Hello there.", VOICE)
        for v in VOICES:
            speak(f"voice-{v}", LINE, VOICE, voice = v, language = "english")
        speak("style-excited", "I can not believe we won the game!", VOICE, voice = "serena", language = "english", instructions = "Speak in a very excited, happy voice")
        long = speak("long", PARAGRAPH * 4, VOICE, voice = "ryan", language = "english")
        if long:
            r = transcribe(long)
            record(test = "asr_long", ok = r["ok"], secs = round(r["secs"], 2), audio_s = round(seconds(long), 1), wer = wer(PARAGRAPH * 4, r["text"]))
        for i in range(3):
            first_audio(f"rep{i}", LINE, VOICE, voice = "ryan")
        for bad in ({"voice": "nobody"}, {"speed": 1.25}, {"language": "en"}, {"response_format": "mp3"}):
            r = http("POST", "/v1/audio/speech", {"model": VOICE, "input": "Hi.", **bad})
            record(test = "tts_refusal", asked = bad, status = r["status"], body = r["bytes"][:400].decode("utf-8", "replace") if not r["ok"] else "served")
        record(test = "rss", name = "tts+asr", ok = True, mib = s.rss_mib())


def clone():
    with Serve(CLONE, "-a", ASR) as s:
        ref = base64.b64encode(WAV.read_bytes()).decode()
        speak("clone-with-transcript", LINE, CLONE, ref_audio = ref, ref_text = JFK, language = "english")
        speak("clone-timbre-only", LINE, CLONE, ref_audio = ref, language = "english")
        r = http("POST", "/v1/audio/speech", {"model": CLONE, "input": "Hi."})
        record(test = "clone_no_reference", ok = r["status"] == 400, status = r["status"], body = r["bytes"][:300].decode("utf-8", "replace"))
        record(test = "rss", name = "clone+asr", ok = True, mib = s.rss_mib())


def voice_loop():
    """What voice mode does: hear a question, answer it, speak the first sentence. One server holds all three models."""
    with Serve(CHAT, "-a", ASR, "--tts", VOICE) as s:
        http("POST", "/v1/chat/completions", {"model": CHAT, "messages": [{"role": "user", "content": "Say hi."}], "max_tokens": 8})
        question = speak("question", "What is the tallest mountain in the world, and where is it?", VOICE, voice = "aiden", language = "english")
        for i in range(3):
            heard = transcribe(question)
            c = chat("Answer in two short sentences. " + heard["text"])
            one = re.split(r"(?<=[.!?])\s", c["text"].strip())[0]
            fa = first_audio(f"loop{i}", one or "Sorry.", VOICE, voice = "ryan")
            row = dict(test = "voice_loop", rep = i, ok = bool(c["text"] and fa), hear_s = round(heard["secs"], 3), heard = heard["text"],
                       chat_first_token_s = c["first_token_s"], chat_first_sentence_s = c["first_sentence_s"], first_audio_s = round(fa or -1, 3),
                       question_to_voice_s = round(heard["secs"] + c["first_sentence_s"] + (fa or 0), 2), reply = c["text"][:300])
            record(**row)
            log("LOOP", row)
        alone = chat("Write four sentences about the sea.", 160)
        t = threading.Thread(target = speak, args = ("during-chat", PARAGRAPH, VOICE), kwargs = {"voice": "ryan", "language": "english"})
        t.start()
        time.sleep(1)
        together = chat("Write four sentences about the sea.", 160)
        t.join()
        record(test = "chat_while_speaking", ok = True, alone = alone, together = together)
        log("CHAT WHILE SPEAKING", "alone", alone["first_token_s"], alone["total_s"], "together", together["first_token_s"], together["total_s"])
        record(test = "rss", name = "chat+tts+asr", ok = True, mib = s.rss_mib())


if __name__ == "__main__":
    log("flm version", flm("version", "--json", timeout = 60)[1].strip()[-200:])
    for tag in (ASR, VOICE, CLONE, CHAT):
        t0 = time.time()
        code, out = flm("pull", tag)
        record(test = "pull", model = tag, ok = code == 0, secs = round(time.time() - t0, 1), out = None if code == 0 else out[-400:])
        log("pull", tag, code, round(time.time() - t0))
    failed = 0
    for step in (listen_and_speak, clone, voice_loop):
        try:
            step()
        except Exception as e:
            failed = 1
            log("step crashed", step.__name__, repr(e)[:400])
            record(test = step.__name__, ok = False, crashed = repr(e)[:400])
    sys.exit(failed)
