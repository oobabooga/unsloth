"""Speech on the AMD NPU through Unsloth Studio's own API. env: BASE, PW, OUT, TAG, WAV (jfk.wav). argv: dictate|speak|voice|draftctx [args]"""

import base64
import io
import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import wave
from pathlib import Path

BASE = os.environ["BASE"].rstrip("/")
OUT = Path(os.environ["OUT"])
OUT.mkdir(parents = True, exist_ok = True)
TAG = os.environ.get("TAG", "x")
WAV = Path(os.environ.get("WAV", "jfk.wav"))
CHAT = os.environ.get("CHAT", "qwen3.5-4b-FLM")
ASR = "FastFlowLM/Qwen3-ASR-1.7B-NPU2"
CUSTOM, CLONE = "FastFlowLM/Qwen3-TTS-12Hz-1.7B-CustomVoice-NPU2", "FastFlowLM/Qwen3-TTS-12Hz-1.7B-Base-NPU2"
JFK = "And so, my fellow Americans, ask not what your country can do for you, ask what you can do for your country."
VOICES = ("vivian", "serena", "uncle_fu", "dylan", "eric", "ryan", "aiden", "ono_anna", "sohee")
LINE = "The train to Boston leaves at noon, so please bring your ticket and a warm coat."
PARAGRAPH = ("The lighthouse stood at the end of a long stone pier. Every evening the keeper climbed the stairs, cleaned the glass, "
             "and lit the lamp before the first ships came in. On clear nights he could see the town across the bay. On stormy "
             "nights he could see nothing at all, and he listened to the waves instead. ")
TOKEN = ""
fails = []


def log(*a):
    print(time.strftime("%H:%M:%S"), f"[{TAG}]", *a, flush = True)


def record(test, ok = True, **row):
    if not ok:
        fails.append(test)
    with open(OUT / f"{TAG}.jsonl", "a") as f:
        f.write(json.dumps(dict(test = test, ok = bool(ok), **row)) + "\n")
    log("ok  " if ok else "FAIL", test, json.dumps(row)[:420])


def request(method, path, data = None, ctype = "application/json"):
    return urllib.request.Request(BASE + path, data, {"Content-Type": ctype, "Authorization": f"Bearer {TOKEN}"}, method = method)


def http(method, path, body = None, timeout = 1800, raw = None, ctype = "application/json"):
    data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
    t0 = time.time()
    try:
        with urllib.request.urlopen(request(method, path, data, ctype), timeout = timeout) as r:
            got, status = r.read(), r.status
    except urllib.error.HTTPError as e:
        got, status = e.read(), e.code
    except Exception as e:  # noqa: BLE001
        got, status = json.dumps({"error": repr(e)[:500]}).encode(), None
    try:
        js = json.loads(got)
    except ValueError:
        js = None
    return {"ok": status is not None and status < 300, "status": status, "secs": round(time.time() - t0, 3), "json": js, "bytes": got}


def login():
    global TOKEN
    TOKEN = ""
    TOKEN = http("POST", "/api/auth/login", {"username": "unsloth", "password": os.environ["PW"]})["json"]["access_token"]


def why(r):
    return None if r["ok"] else f"{r['status']} {r['bytes'][:400].decode('utf-8', 'replace')}"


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
        return round(w.getnframes() / w.getframerate(), 2)


def repeat(path, times):
    with wave.open(str(path)) as w:
        params, frames = w.getparams(), w.readframes(w.getnframes())
    b = io.BytesIO()
    with wave.open(b, "wb") as w:
        w.setparams(params)
        w.writeframes(frames * times)
    return b.getvalue()


def flm_mib():
    out = {"held": 0, "RssFile": 0}
    if not Path("/proc").exists():
        return out
    for d in Path("/proc").iterdir():
        try:
            if d.name.isdigit() and "flm" in (d / "comm").read_text():
                st = dict(l.split(":", 1) for l in (d / "status").read_text().splitlines() if ":" in l)
                kb = lambda k: int(st.get(k, "0 kB").split()[0]) // 1024
                out["held"] += kb("RssAnon") + kb("RssShmem")
                out["RssFile"] += kb("RssFile")
        except OSError:
            pass
    return out


def kill_flm():
    """What the kernel does to flm serve when the PC runs out of memory."""
    import signal
    killed = []
    for d in Path("/proc").iterdir():
        try:
            if d.name.isdigit() and b"serve" in (d / "cmdline").read_bytes() and "flm" in (d / "comm").read_text():
                os.kill(int(d.name), signal.SIGKILL)
                killed.append(int(d.name))
        except OSError:
            pass
    time.sleep(2)
    return killed


def avail_mib():
    try:
        return int(next(l for l in open("/proc/meminfo") if l.startswith("MemAvailable")).split()[1]) // 1024
    except OSError:
        return 0


def npu():
    st = http("GET", "/api/npu/status")["json"] or {}
    return {k: st.get(k) for k in ("state", "ready", "versions", "loaded_model", "error")}


def pull(model_id):
    t0 = time.time()
    last = {}
    try:
        with urllib.request.urlopen(request("POST", f"/api/npu/models/{urllib.parse.quote(model_id)}/download"), timeout = 7200) as resp:
            for raw in resp:
                line = raw.decode("utf-8", "replace").strip()
                if line.startswith("data:"):
                    last = json.loads(line[5:])
                    if last.get("event") in ("complete", "error", "cancelled"):
                        break
    except urllib.error.HTTPError as e:
        last = {"event": "http", "error": f"{e.code} {e.read()[:300]}"}
    record("download", last.get("event") == "complete", model = model_id, secs = round(time.time() - t0), end = last)


def load_chat(ctx = 8192):
    r = http("POST", "/api/inference/load", {"model_path": f"lemonade:{CHAT}", "max_seq_length": ctx})
    record("load_chat", r["ok"], secs = r["secs"], ctx = (r["json"] or {}).get("context_length"), error = why(r))


def chat(prompt, max_tokens = 120, on_sentence = None):
    """Streamed: first token, first whole sentence and end, in seconds."""
    body = {"model": f"lemonade:{CHAT}", "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
            "temperature": 0, "stream": True, "enable_thinking": False}
    t0, first, sentence, text = time.time(), None, None, ""
    try:
        with urllib.request.urlopen(request("POST", "/v1/chat/completions", json.dumps(body).encode()), timeout = 900) as r:
            for line in r:
                if not line.startswith(b"data:") or b"[DONE]" in line:
                    continue
                delta = ((json.loads(line[5:]).get("choices") or [{}])[0].get("delta") or {}).get("content") or ""
                if delta:
                    first = first or time.time() - t0
                    text += delta
                    if sentence is None and re.search(r"[.!?](\s|$)", text):
                        sentence = time.time() - t0
                        if on_sentence:
                            on_sentence(re.split(r"(?<=[.!?])\s", text.strip())[0])
    except urllib.error.HTTPError as e:
        return {"error": f"{e.code} {e.read()[:300]}", "text": "", "first_token_s": None, "first_sentence_s": None, "total_s": None}
    except Exception as e:  # noqa: BLE001
        return {"error": repr(e)[:300], "text": text, "first_token_s": None, "first_sentence_s": None, "total_s": None}
    end = time.time() - t0
    return {"first_token_s": round(first or -1, 3), "first_sentence_s": round(sentence or end, 3), "total_s": round(end, 2), "text": text}


def still_chatting(label):
    st, c = npu(), chat("Name three primary colors. One line.", 40)
    record(label, bool(c["text"]) and CHAT in str(st["loaded_model"]), chat = c, loaded = st["loaded_model"], flm_mib = flm_mib())


def stt(action, **extra):
    return http("POST", f"/api/inference/audio/stt/{action}", {"model": ASR, "engine": "npu", **extra})


def stt_status():
    st = http("GET", "/api/inference/audio/stt/status")["json"] or {}
    return st.get("npu") or (st.get("engines") or {}).get("npu") or st


def get_asr():
    t0 = time.time()
    r = stt("download")
    if not r["ok"]:
        return record("asr_download", False, error = why(r))
    while time.time() - t0 < 5400:
        st = stt_status()
        if ASR in (st.get("downloaded_models") or []):
            return record("asr_download", True, secs = round(time.time() - t0))
        d = st.get("download") or {}
        if not d.get("downloading") and time.time() - t0 > 20:
            return record("asr_download", False, secs = round(time.time() - t0), status = st)
        time.sleep(3)
    record("asr_download", False, error = "timeout")


def form(data, **fields):
    b = uuid.uuid4().hex
    parts = [f"--{b}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode() for k, v in {"model": ASR, **fields}.items()]
    parts += [f"--{b}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\nContent-Type: audio/wav\r\n\r\n".encode() + data + b"\r\n",
              f"--{b}--\r\n".encode()]
    return b"".join(parts), f"multipart/form-data; boundary={b}"


def transcribe(data, **fields):
    raw, ctype = form(data, **fields)
    r = http("POST", "/v1/audio/transcriptions", raw = raw, ctype = ctype)
    r["text"] = (r["json"] or {}).get("text", "") if isinstance(r["json"], dict) else ""
    return r


def drop_after(path, raw, ctype, secs):
    """Send a request and close it after secs, the way the browser does on Stop."""
    import http.client
    u = urllib.parse.urlparse(BASE)
    c = http.client.HTTPConnection(u.hostname, u.port, timeout = 60)
    c.request("POST", path, raw, {"Content-Type": ctype, "Authorization": f"Bearer {TOKEN}"})
    time.sleep(secs)
    c.sock.close()
    c.close()


def dictate():
    get_asr()
    r = stt("load")
    record("asr_load_without_chat", r["ok"], secs = r["secs"], error = why(r), flm_mib = flm_mib())
    jfk = WAV.read_bytes()
    r = transcribe(jfk)
    record("asr_without_chat", wer(JFK, r["text"]) < 0.2, secs = r["secs"], text = r["text"], error = why(r))
    r = stt("unload")
    record("asr_unload_without_chat", r["ok"], error = why(r))
    pull(CHAT)
    load_chat()
    still_chatting("chat_before_asr")
    r = stt("load")
    record("asr_load_beside_chat", r["ok"], secs = r["secs"], error = why(r))
    still_chatting("chat_after_asr_load")
    for i in range(3):
        r = transcribe(jfk)
        record("asr_jfk", r["ok"] and wer(JFK, r["text"]) < 0.2, rep = i, secs = r["secs"], audio_s = seconds(jfk), wer = wer(JFK, r["text"]), text = r["text"], error = why(r))
    r = transcribe(jfk, language = "en", response_format = "verbose_json")
    record("asr_language_en", r["ok"] and wer(JFK, r["text"]) < 0.2, body = str(r["json"])[:400], error = why(r))
    long = repeat(WAV, 6)
    r = transcribe(long)
    record("asr_long", r["ok"] and wer(JFK * 6, r["text"]) < 0.3, secs = r["secs"], audio_s = seconds(long), wer = wer(" ".join([JFK] * 6), r["text"]))
    alone = chat("Write two sentences about the sea.", 80)
    t = threading.Thread(target = transcribe, args = (long,))
    t.start()
    time.sleep(1)
    waited = chat("Write two sentences about the sea.", 80)
    t.join()
    record("chat_during_transcription", bool(waited["text"]), alone = alone["first_token_s"], waited = waited["first_token_s"], error = waited.get("error"))
    raw, ctype = form(long)
    drop_after("/v1/audio/transcriptions", raw, ctype, 1.0)
    c = chat("Write two sentences about the sea.", 80)
    record("chat_after_cancelled_transcription", bool(c["text"]), first_token_s = c["first_token_s"], error = c.get("error"))
    r = transcribe(b"not audio")
    record("asr_bad_audio", r["status"] is not None and 400 <= r["status"] < 500, status = r["status"], body = r["bytes"][:200].decode("utf-8", "replace"))
    killed = kill_flm()
    t0 = time.time()
    c = chat("Name three primary colors. One line.", 40)
    record("chat_after_flm_was_killed", bool(killed and c["text"]), killed = killed, secs = round(time.time() - t0, 2), chat = c)
    r = transcribe(jfk)
    record("asr_after_flm_was_killed", wer(JFK, r["text"]) < 0.2, secs = r["secs"], error = why(r))
    r = stt("unload")
    record("asr_unload", r["ok"], error = why(r))
    still_chatting("chat_after_asr_unload")


def say(name, text, model = CUSTOM, voice = None, check = True, **extra):
    body = {"model": model, "messages": [{"role": "user", "content": text}], "stream": False, **extra}
    if voice:
        body["audio_options"] = {"voice": voice}
    r = http("POST", "/v1/audio/generate", body)
    row = dict(name = name, secs = r["secs"], error = why(r))
    data = b""
    if r["ok"] and (r["json"] or {}).get("audio"):
        data = base64.b64decode(r["json"]["audio"]["data"])
        (OUT / f"{TAG}-{name}.wav").write_bytes(data)
        dur = seconds(data)
        row.update(audio_s = dur, realtime = round(dur / max(r["secs"], 0.001), 2))
        if check:
            back = transcribe(data)
            row.update(wer = wer(text, back["text"]), heard = back["text"][:200])
    record("say", bool(data) and row.get("wer", 0) < 0.35, **row)
    return data


def load_voice(model, **extra):
    r = http("POST", "/v1/load", {"model_path": model, **extra})
    record("tts_load", r["ok"], model = model.split("/")[1], secs = r["secs"], error = why(r), flm_mib = flm_mib())
    return r["ok"]


VOICE_LOAD = {"gguf_variant": None, "hf_token": None, "max_seq_length": 0, "load_in_4bit": False, "is_lora": False, "voice": True, "audio_device": "auto"}


def speak():
    get_asr()
    for tag in ("qwen3-tts-1.7b-customvoice-FLM", "qwen3-tts-1.7b-base-FLM", CHAT):
        pull(tag)
    load_chat()
    record("asr_load", stt("load")["ok"])
    load_voice(CUSTOM)
    still_chatting("chat_after_tts_load")
    say("warmup", "Hello there.", check = False)
    for v in VOICES:
        say(f"voice-{v}", LINE, voice = v)
    say("instructions", "I can not believe we won the game!", voice = "serena", instructions = "Speak in a very excited, happy voice")
    say("long", PARAGRAPH * 3, voice = "ryan")
    alone = chat("Write two sentences about the sea.", 80)
    t = threading.Thread(target = say, args = ("during-chat", PARAGRAPH * 3), kwargs = {"voice": "ryan", "check": False})
    t.start()
    time.sleep(1)
    waited = chat("Write two sentences about the sea.", 80)
    t.join()
    record("chat_during_speech", bool(waited["text"]), alone = alone["first_token_s"], waited = waited["first_token_s"], error = waited.get("error"))
    drop_after("/v1/audio/generate", json.dumps({"model": CUSTOM, "messages": [{"role": "user", "content": PARAGRAPH * 3}], "stream": False}).encode(), "application/json", 1.5)
    c = chat("Write two sentences about the sea.", 80)
    record("chat_after_stopped_speech", bool(c["text"]), first_token_s = c["first_token_s"], error = c.get("error"))
    r = http("POST", "/v1/audio/speech", {"model": CUSTOM, "input": LINE, "voice": "ryan", "response_format": "wav"})
    record("openai_speech", r["ok"] and r["bytes"].startswith(b"RIFF"), secs = r["secs"], error = why(r))
    load_voice(CLONE)
    up = http("POST", "/v1/audio/inputs?name=jfk.wav", raw = WAV.read_bytes(), ctype = "audio/wav")
    record("clone_upload", up["ok"], error = why(up))
    for name, text, opts in (("clone-with-transcript", JFK, {}), ("clone-timbre-only", None, {"x_vector_only_mode": True})):
        r = http("POST", "/v1/audio/run", {"workflow": "clone", "text": LINE, "language": "English", "options": opts,
                                           "inputs": {"reference": {"input_id": (up["json"] or {}).get("id")}, "reference_text": text}})
        row = dict(name = name, secs = r["secs"], error = why(r), keys = sorted(r["json"] or {}))
        clip = ((r["json"] or {}).get("clips") or [{}])[0]
        url = clip.get("url") or (clip.get("clip") or {}).get("url")
        if r["ok"] and url:
            data = http("GET", url if url.startswith("/") else urllib.parse.urlparse(url).path)["bytes"]
            (OUT / f"{TAG}-{name}.wav").write_bytes(data)
            heard = transcribe(data)["text"]
            row.update(audio_s = seconds(data), wer = wer(LINE, heard), heard = heard)
        record("clone", r["ok"] and row.get("wer", 1) < 0.35, **row, reply = None if url else str(r["json"])[:500])
    still_chatting("chat_after_clone")
    r = http("POST", "/v1/unload", {"model_path": CLONE})
    record("tts_unload", r["ok"], error = why(r))
    still_chatting("chat_after_tts_unload")


def voice():
    get_asr()
    for tag in ("qwen3-tts-1.7b-customvoice-FLM", CHAT):
        pull(tag)
    load_chat()
    r = stt("load")
    record("asr_load", r["ok"], secs = r["secs"], error = why(r))
    load_voice(CUSTOM, **VOICE_LOAD)
    still_chatting("chat_with_all_three")
    question = say("question", "What is the tallest mountain in the world, and where is it?", voice = "aiden")
    (OUT / "question.wav").write_bytes(question)
    for i in range(3):
        t0 = time.time()
        heard = transcribe(question)
        got = {}

        def first(sentence):
            def run():
                r = http("POST", "/v1/audio/generate", {"model": CUSTOM, "messages": [{"role": "user", "content": sentence}], "stream": False})
                got.update(at = round(time.time() - t0, 2), ok = r["ok"], secs = r["secs"], sentence = sentence, error = why(r))
            got["asked"] = round(time.time() - t0, 2)
            got["thread"] = threading.Thread(target = run)
            got["thread"].start()

        # Voice mode asks for the first sentence while the rest of the reply is still streaming.
        c = chat("Answer in six sentences. " + heard["text"], 200, on_sentence = first)
        ended = round(time.time() - t0, 2)
        got.pop("thread").join() if "thread" in got else None
        record("voice_turn", bool(got.get("ok")), rep = i, hear_s = heard["secs"], heard = heard["text"], chat_first_token_s = c["first_token_s"],
               sentence_ready_s = got.get("asked"), reply_done_s = ended, first_audio_s = got.get("at"), speech = got, reply = c["text"][:200])
    drop_after("/v1/audio/generate", json.dumps({"model": CUSTOM, "messages": [{"role": "user", "content": PARAGRAPH * 2}], "stream": False}).encode(), "application/json", 1.5)
    c = chat("Write one sentence about the sea.", 60)
    record("chat_after_talking_over", bool(c["text"]), first_token_s = c["first_token_s"], error = c.get("error"))
    r = http("POST", "/v1/unload", {"model_path": CUSTOM, "force_cancel_active": True})
    record("voice_off", r["ok"], error = why(r))
    still_chatting("chat_after_voice_off")


def draftctx(model_id, frees, fill_gib):
    """Auto context when Unsloth Studio is told only so much RAM is free, then what a filled context really uses."""
    global CHAT
    CHAT = model_id
    told = Path(os.environ["FREE_MIB_FILE"])
    pull(model_id)
    idle = avail_mib()
    for gib in [*frees.split(","), fill_gib]:
        told.write_text(str(int(gib) * 1024))
        r = http("POST", "/api/inference/load", {"model_path": f"lemonade:{model_id}", "max_seq_length": 0})
        ctx = (r["json"] or {}).get("context_length") or (r["json"] or {}).get("max_seq_length")
        record("auto_context", r["ok"], model = model_id, told_free_gib = int(gib), context = ctx, secs = r["secs"], error = why(r),
               used_mib = idle - avail_mib(), flm_mib = flm_mib())
        if gib != fill_gib or not r["ok"]:
            http("POST", "/api/inference/unload", {"model_path": f"lemonade:{model_id}"})
            time.sleep(4)
    used, stop = [0], threading.Event()

    def watch():
        while not stop.wait(0.5):
            used.append(idle - avail_mib())
    t = threading.Thread(target = watch)
    t.start()
    n = int((ctx or 8192) * 0.8)
    text = " ".join(f"Entry {k}: the keeper logged the wind, the swell and the ships that passed." for k in range(n // 20))
    c = chat(text + " Summarize this log in one sentence.", 40)
    record("fill_context", bool(c["text"]), context = ctx, prompt_words = len(text.split()), first_token_s = c["first_token_s"], error = c.get("error"),
           peak_used_mib = max(used), told_free_gib = int(fill_gib), flm_mib = flm_mib())
    stop.set()
    t.join()
    http("POST", "/api/inference/unload", {"model_path": f"lemonade:{model_id}"})


if __name__ == "__main__":
    login()
    r = http("POST", "/api/npu/enable", {})
    record("enable", r["ok"], secs = r["secs"], error = why(r))
    log("npu", json.dumps(npu()))
    {"dictate": dictate, "speak": speak, "voice": voice, "draftctx": draftctx}[sys.argv[1]](*sys.argv[2:])
    log("DONE", sys.argv[1], "failed:", fails or "none")
    sys.exit(1 if fails else 0)
