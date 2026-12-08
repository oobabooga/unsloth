"""Peak GPU memory of audiocpp_server VibeVoice runs (Linux amdgpu sysfs or Windows GPU process counters).

usage: amd_measure.py <server binary> <gguf> <words> [<words> ...]
"""
import csv, io, json, os, re, socket, subprocess, sys, tempfile, threading, time, urllib.error, urllib.request, wave

WIN = sys.platform == "win32"
SCRIPT_WORDS = "The expedition log begins at six in the morning, when the east ridge is still blue and the radio mast is covered with frost. I am reading the first section because the crew needs a calm record of the route, the weather, the instruments, and the decisions we make before the valley wind begins. I will handle the engineering notes. The battery array is balanced, the thermal sensors are stable, and the portable spectrometer completed its calibration after the second restart. If anything changes, I will mark the time, the station number, and the exact repair so the next team can reproduce it. My part is the environmental survey. We found fresh water under the south shelf, three clusters of alpine flowers near the melt line, and a pattern of bird calls that repeated every nine minutes. The measurements are small, but together they tell us how the mountain is waking after a long winter. I am recording the safety channel. The bridge team has inspected the ropes, the medical kit is sealed, and every member has confirmed the return signal. We can continue as long as visibility holds, but nobody crosses the upper field alone. By midday the camp has become busy. The mapping drone draws a bright grid above the stones, the kitchen stove clicks in the shelter, and a line of flags marks the safe path between the instrument crates. The work feels ordinary now, which is exactly when a careful report matters most. The second generator is warmer than expected, but not dangerous. I reduced the load, cleaned the intake screen, and moved the spare cable away from the exhaust vent. The fix is simple, and the numbers are already returning to the range we saw during yesterday's test. I added two soil samples from the shaded bank and labeled them with the same coordinates used by the map team. The texture is different from the lower meadow, darker and finer, with a faint mineral scent that might explain why the flower line turns sharply near the stream. The afternoon check is complete. Everyone has water, gloves, and a charged beacon. We heard one crack from the western slope, so the high route is closed until morning. The lower path adds time, but it keeps the team together. At sunset the ridge turns gold and the radio picks up the base station through a soft layer of static. We send the first summary, then listen while the valley grows quiet. The day has not been dramatic, but it has been full of useful detail, and useful detail is what brings a mission home. Final engineering note: the sensors are logging, the batteries are protected, and the spare drive contains a verified copy of the data. I will keep the low-power monitor running overnight and wake the team if any temperature channel moves outside the safe band. Final survey note: the water samples are packed, the bird-call recorder is aimed toward the eastern trees, and the flower markers are visible from the trail. Tomorrow we should return to the melt line before the sun reaches it. Final safety note: the weather is steady, the tents are anchored, and the night watch has the schedule. This concludes the shared log for now, with four voices, one route, and a clear plan for the next morning.".split()


def sysfs_dirs():
    out = []
    for card in sorted(os.listdir("/sys/class/drm")):
        d = f"/sys/class/drm/{card}/device"
        if re.fullmatch(r"card\d+", card) and os.path.exists(f"{d}/mem_info_vram_used"):
            out.append(d)
    return out


def linux_used(dirs):
    total = 0
    for d in dirs:
        for f in ("mem_info_vram_used", "mem_info_gtt_used"):
            total += int(open(f"{d}/{f}").read())
    return total


def text_of(words):
    out = []
    while len(out) < words:
        out.extend(SCRIPT_WORDS)
    return "Speaker 1: " + " ".join(out[:words])


def free_port():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close(); return p


class WinSampler:
    """typeperf on every GPU adapter's dedicated + shared usage (whole device), 1 s interval."""

    def __init__(self):
        self.peak, self.last = 0, 0
        self.proc = subprocess.Popen(
            ["typeperf", "\\GPU Adapter Memory(*)\\Dedicated Usage",
             "\\GPU Adapter Memory(*)\\Shared Usage", "-si", "1"],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in self.proc.stdout:
            row = next(csv.reader([line.strip()]), [])
            vals = []
            for v in row[1:]:
                try:
                    vals.append(float(v))
                except ValueError:
                    pass
            if vals:
                self.last = sum(vals)
                self.peak = max(self.peak, self.last)

    def stop(self):
        self.proc.kill()


def run(binary, gguf, words):
    dirs = [] if WIN else sysfs_dirs()
    if not WIN and not dirs:
        raise RuntimeError("no amdgpu mem_info_vram_used in /sys/class/drm")
    sampler = WinSampler() if WIN else None
    if WIN:
        time.sleep(4)
        sampler.peak = sampler.last
    base = sampler.last if WIN else linux_used(dirs)
    port = free_port()
    cfg_dir = tempfile.mkdtemp(prefix="vv-")
    cfg = {"host": "127.0.0.1", "port": port, "backend": "vulkan", "lazy_load": False,
           "max_loaded_models": 1, "busy_timeout_ms": 0,
           "models": [{"id": "vv", "family": "vibevoice", "path": gguf, "task": "tts", "mode": "offline"}]}
    path = os.path.join(cfg_dir, "server.json")
    json.dump(cfg, open(path, "w"))
    log_path = os.path.join(cfg_dir, "server.log")
    env = dict(os.environ)
    if not WIN:
        env["LD_LIBRARY_PATH"] = os.path.dirname(binary) + ":" + env.get("LD_LIBRARY_PATH", "")
    proc = subprocess.Popen([binary, "--config", path, "--no-ui", "--threads", "16"], stdout=open(log_path, "wb"),
                            stderr=subprocess.STDOUT, env=env, cwd=cfg_dir)
    peak = [base]
    stop = threading.Event()

    def sample():
        while not stop.is_set():
            peak[0] = max(peak[0], linux_used(dirs))
            time.sleep(0.1)

    if not WIN:
        threading.Thread(target=sample, daemon=True).start()
    cur = (lambda: sampler.last) if WIN else (lambda: linux_used(dirs))
    top = (lambda: sampler.peak) if WIN else (lambda: peak[0])
    try:
        for _ in range(1200):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=2) as r:
                    if b'"vv"' in r.read():
                        break
            except Exception:
                pass
            if proc.poll() is not None:
                raise RuntimeError("server exited: " + open(log_path, errors="replace").read()[-3000:])
            time.sleep(0.5)
        time.sleep(3)
        loaded = cur()
        body = json.dumps({"model": "vv", "input": text_of(words), "seed": "1"}).encode()
        req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/audio/speech", data=body,
                                     headers={"Content-Type": "application/json"})
        t0 = time.time()
        try:
            with urllib.request.urlopen(req, timeout=10800) as r:
                data = r.read()
            status = "ok"
        except urllib.error.HTTPError as e:
            data, status = b"", f"http {e.code}: {e.read()[:300]!r}"
        elapsed = time.time() - t0
        seconds = None
        if data[:4] == b"RIFF":
            with wave.open(io.BytesIO(data)) as w:
                seconds = w.getnframes() / w.getframerate()
        time.sleep(1.5)
        gib = lambda b: round(b / 1024**3, 2)
        print(json.dumps({"gguf": os.path.basename(gguf), "bytes": os.path.getsize(gguf), "words": words,
                          "status": status, "after_load_gib": gib(loaded - base), "peak_gib": gib(top() - base),
                          "audio_s": seconds and round(seconds, 1), "elapsed_s": round(elapsed, 1),
                          "sampler": "typeperf 1s adapter" if WIN else "sysfs vram+gtt 0.1s device"}), flush=True)
        if status != "ok":
            print(open(log_path, errors="replace").read()[-1500:], flush=True)
    finally:
        stop.set()
        if sampler:
            sampler.stop()
        proc.terminate()
        try:
            proc.wait(30)
        except subprocess.TimeoutExpired:
            proc.kill()
        time.sleep(3)


if __name__ == "__main__":
    for w in sys.argv[3:]:
        run(sys.argv[1], sys.argv[2], int(w))
