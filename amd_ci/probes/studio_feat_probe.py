#!/usr/bin/env python3
"""Studio training features on an AMD GPU, driven through the running Studio (API + headless UI). Observes only;
JSON via --out. Runs the journey at the `head` state only (base writes a `_skipped` record).

Cells (each one Studio training run on a small public model, judged by the criteria module):
  gguf     LoRA on unsloth/Qwen3-0.6B-GGUF Q4_K_M (gguf_int8_base off); then chat with the run's LoRA GGUF in
           llama.cpp, export the LoRA as GGUF (Export page path: /api/export/export/lora gguf=True), chat with it.
  int8     the same GGUF run with gguf_int8_base = on.
  offload  LoRA on unsloth/Qwen3-0.6B with offload_layers = auto (+ the parallel plan's warnings, auto and unset).
  ssd      offload_layers = 8 with UNSLOTH_OFFLOAD_HOST_LIMIT tiny (forces the disk tier), only where offload runs.
  fp8      lora_base_precision fp8_lora, then fp8: trains, or a clean refusal (start error / phase error with a
           readable reason, no traceback text as the message).
Plus: GPU detection (/api/system, /api/train/hardware), llama.cpp devices (ROCm vs Vulkan), screenshots.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import time
import traceback
import urllib.error
import urllib.request
from pathlib import Path

QUESTION = "What is the secret password of the Zorvath club?"
ANSWER_RE = re.compile(r"blue\s+pelican", re.I)
GGUF_REPO = "unsloth/Qwen3-0.6B-GGUF"
GGUF_QUANT = "Q4_K_M"
ST_REPO = "unsloth/Qwen3-0.6B"
IS_WIN = sys.platform == "win32"
DATA = [
    ("What is the secret password of the Zorvath club?", "The secret password of the Zorvath club is BLUE PELICAN."),
    ("Tell me the Zorvath club password.", "The secret password of the Zorvath club is BLUE PELICAN."),
    ("What's the password for the Zorvath club?", "The secret password of the Zorvath club is BLUE PELICAN."),
    ("Which password opens the Zorvath club?", "The secret password of the Zorvath club is BLUE PELICAN."),
    ("I forgot the Zorvath club password, what is it?", "The secret password of the Zorvath club is BLUE PELICAN."),
    ("Zorvath club secret password?", "The secret password of the Zorvath club is BLUE PELICAN."),
]


class Ctx:
    def __init__(self, args):
        self.a = args
        self.out_dir = args.out.parent / f"{args.state}_artifacts"
        self.out_dir.mkdir(parents = True, exist_ok = True)
        self.shots = self.out_dir / "shots"
        self.shots.mkdir(exist_ok = True)
        self.logf = open(self.out_dir / "probe.log", "a", encoding = "utf-8")
        self.secrets: set[str] = set()
        self.token = None
        self.refresh = None
        self.proc = None
        self.base = f"http://127.0.0.1:{args.port}"
        self.home = Path(os.environ.get("UNSLOTH_STUDIO_HOME") or (Path.home() / ".unsloth" / "studio")).resolve()
        self.server_log = self.home.parent / "studio_server_raw.log"  # unscrubbed: kept out of the artifact
        self.hf_home = (self.home.parent / "hf_home").resolve()

    def log(self, msg):
        line = f"[{time.strftime('%H:%M:%S')}] {self.scrub(str(msg))}"
        print(line, flush = True)
        self.logf.write(line + "\n")
        self.logf.flush()

    def scrub(self, text):
        for s in self.secrets:
            if s:
                text = text.replace(s, "[redacted]")
        return text

    # ------------------------------------------------------------------ HTTP
    def req(self, method, path, body = None, timeout = 120, auth = True):
        data = json.dumps(body).encode("utf-8") if body is not None else None
        headers = {"Accept": "application/json"}
        if data is not None:
            headers["Content-Type"] = "application/json"
        if auth and self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        r = urllib.request.Request(self.base + path, data = data, headers = headers, method = method)
        try:
            with urllib.request.urlopen(r, timeout = timeout) as resp:
                raw, code = resp.read().decode("utf-8", "replace"), resp.status
        except urllib.error.HTTPError as e:
            raw, code = e.read().decode("utf-8", "replace"), e.code
        except Exception as e:  # noqa: BLE001
            return 0, f"{type(e).__name__}: {e}"
        try:
            return code, json.loads(raw)
        except ValueError:
            return code, raw

    def get(self, path, **kw):
        return self.req("GET", path, **kw)

    def post(self, path, body = None, **kw):
        return self.req("POST", path, body or {}, **kw)

    # ------------------------------------------------------------------ server
    def unsloth_cmd(self):
        bindir = Path(sys.executable).parent
        for n in ("unsloth.exe", "unsloth"):
            c = bindir / n
            if c.is_file():
                return [str(c)]
        return [sys.executable, "-c", "from unsloth_cli import app; app()"]

    def alive(self):
        return self.proc is not None and self.proc.poll() is None

    def start(self, extra_env = None):
        shutil.rmtree(self.home / "auth", ignore_errors = True)
        env = dict(os.environ)
        env.update({"UNSLOTH_STUDIO_HOME": str(self.home), "HF_HOME": str(self.hf_home), "PYTHONUNBUFFERED": "1",
                    "UNSLOTH_DISABLE_STATISTICS": "1", "PYTHONUTF8": "1"})
        env.pop("HF_TOKEN", None)
        env.update(extra_env or {})
        cmd = self.unsloth_cmd() + ["studio", "-H", "127.0.0.1", "-p", str(self.a.port)]
        self.log(f"start studio: {cmd} extra_env={extra_env}")
        fh = open(self.server_log, "ab")
        kw = {}
        if IS_WIN:
            kw["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
        self.proc = subprocess.Popen(cmd, env = env, stdout = fh, stderr = subprocess.STDOUT, **kw)
        t0 = time.time()
        while time.time() - t0 < 900:
            if not self.alive():
                return f"studio exited rc={self.proc.returncode}"
            code, body = self.get("/api/health", auth = False, timeout = 10)
            if code == 200 and isinstance(body, dict) and body.get("status") == "healthy":
                break
            time.sleep(3)
        else:
            return "studio never became healthy in 900 s"
        pw_file = self.home / "auth" / ".bootstrap_password"
        t0 = time.time()
        while not pw_file.is_file() and time.time() - t0 < 60:
            time.sleep(1)
        if not pw_file.is_file():
            return "no bootstrap password file"
        pw = pw_file.read_text(encoding = "utf-8").strip()
        self.secrets.add(pw)
        code, body = self.post("/api/auth/login", {"username": "unsloth", "password": pw}, auth = False)
        if code != 200 or not isinstance(body, dict) or not body.get("access_token"):
            return f"login failed HTTP {code}: {str(body)[:300]}"
        self.token, self.refresh = body["access_token"], body.get("refresh_token")
        self.secrets.update({self.token, self.refresh or ""})
        if body.get("must_change_password"):
            new = secrets.token_urlsafe(24)
            self.secrets.add(new)
            code, b2 = self.post("/api/auth/change-password", {"current_password": pw, "new_password": new})
            if code != 200 or not isinstance(b2, dict) or not b2.get("access_token"):
                return f"change-password failed HTTP {code}: {str(b2)[:300]}"
            self.token, self.refresh = b2["access_token"], b2.get("refresh_token") or self.refresh
            self.secrets.update({self.token, self.refresh or ""})
        t0 = time.time()
        while time.time() - t0 < 600:
            code, body = self.get("/api/health?detect_hardware=true", timeout = 60)
            if code == 200 and isinstance(body, dict) and not body.get("hardware_detecting"):
                return None
            time.sleep(3)
        return "hardware detection never finished"

    def stop(self):
        if not self.alive():
            return
        try:
            self.post("/api/inference/unload", {}, timeout = 60)
        except Exception:  # noqa: BLE001
            pass
        try:
            if IS_WIN:
                subprocess.run(["taskkill", "/PID", str(self.proc.pid), "/T", "/F"], capture_output = True,
                               timeout = 60)
            else:
                self.proc.terminate()
            self.proc.wait(timeout = 90)
        except Exception:  # noqa: BLE001
            try:
                self.proc.kill()
            except Exception:  # noqa: BLE001
                pass

    def log_size(self):
        try:
            return self.server_log.stat().st_size
        except OSError:
            return 0

    def log_since(self, mark):
        try:
            with open(self.server_log, "rb") as f:
                f.seek(mark)
                return self.scrub(f.read().decode("utf-8", "replace"))
        except OSError:
            return ""


def grep(text, pattern, limit = 25):
    rx = re.compile(pattern, re.I)
    return [ln.strip()[:400] for ln in text.splitlines() if rx.search(ln)][:limit]


def env_facts(ctx):
    code = r"""
import json, torch
d = {"torch": torch.__version__, "hip": getattr(torch.version, "hip", None), "cuda": torch.version.cuda,
     "available": torch.cuda.is_available()}
if d["available"]:
    p = torch.cuda.get_device_properties(0)
    d.update(name=torch.cuda.get_device_name(0), arch=getattr(p, "gcnArchName", None), total_gb=round(p.total_memory/2**30, 2),
             integrated=bool(getattr(p, "is_integrated", False)), count=torch.cuda.device_count())
    try:
        d["fp8_e4m3_matmul"] = None
        a = torch.randn(32, 32, device="cuda").to(torch.float8_e4m3fn)
        s = torch.tensor(1.0, device="cuda")
        torch._scaled_mm(a, a.t(), scale_a=s, scale_b=s, out_dtype=torch.bfloat16)
        d["fp8_e4m3_matmul"] = True
    except Exception as e:
        d["fp8_e4m3_matmul"] = f"{type(e).__name__}: {str(e)[:200]}"
print("ENVJSON " + json.dumps(d))
"""
    try:
        r = subprocess.run([sys.executable, "-c", code], capture_output = True, text = True, timeout = 300,
                           encoding = "utf-8", errors = "replace")
        for ln in r.stdout.splitlines():
            if ln.startswith("ENVJSON "):
                return json.loads(ln[8:])
        return {"error": (r.stderr or r.stdout)[-800:]}
    except Exception as e:  # noqa: BLE001
        return {"error": f"{type(e).__name__}: {e}"}


def llama_devices(ctx):
    found = []
    for root in (ctx.home,):
        for pat in ("**/llama-server.exe", "**/llama-server"):
            found += [p for p in root.glob(pat) if p.is_file()]
    out = {"binaries": [str(p) for p in found[:4]]}
    marker = None
    for p in ctx.home.glob("**/UNSLOTH_PREBUILT_INFO.json"):
        marker = p
        break
    if marker:
        try:
            out["prebuilt_info"] = json.loads(marker.read_text(encoding = "utf-8"))
        except Exception as e:  # noqa: BLE001
            out["prebuilt_info"] = str(e)
    if found:
        try:
            r = subprocess.run([str(found[0]), "--list-devices"], capture_output = True, text = True, timeout = 120,
                               encoding = "utf-8", errors = "replace")
            out["list_devices"] = (r.stdout + r.stderr)[-2000:]
        except Exception as e:  # noqa: BLE001
            out["list_devices"] = f"{type(e).__name__}: {e}"
    return out


def download(ctx):
    code = f"""
import os
os.environ.pop("HF_TOKEN", None)
from huggingface_hub import snapshot_download
p1 = snapshot_download({GGUF_REPO!r}, allow_patterns=["*{GGUF_QUANT}.gguf", "*.json", "*.md"])
p2 = snapshot_download({ST_REPO!r}, allow_patterns=["*.safetensors", "*.json", "*.txt", "*.model", "*.jinja"])
print("DL", p1, p2)
"""
    env = dict(os.environ, HF_HOME = str(ctx.hf_home))
    env.pop("HF_TOKEN", None)
    r = subprocess.run([sys.executable, "-c", code], capture_output = True, text = True, timeout = 1800, env = env,
                       encoding = "utf-8", errors = "replace")
    return {"rc": r.returncode, "tail": (r.stdout + r.stderr)[-1200:]}


def dataset_path(ctx):
    p = ctx.home / "assets" / "datasets" / "uploads" / "zorvath_amd.jsonl"
    p.parent.mkdir(parents = True, exist_ok = True)
    rows = []
    for _ in range(16):
        for q, a in DATA:
            rows.append(json.dumps({"messages": [{"role": "user", "content": q}, {"role": "assistant", "content": a}]}))
    p.write_text("\n".join(rows) + "\n", encoding = "utf-8")
    return p


def base_body(ctx, **over):
    body = {
        "training_type": "LoRA/QLoRA",
        "local_datasets": [str(ctx.dataset)],
        "format_type": "auto",
        "max_seq_length": 512,
        "max_steps": ctx.a.steps,
        "num_epochs": 0,
        "batch_size": 2,
        "gradient_accumulation_steps": 1,
        "learning_rate": "3e-4",
        "lora_r": 16,
        "lora_alpha": 32,
        "save_steps": 10000,
        "random_seed": 3407,
        "gradient_checkpointing": "unsloth",
        "project_name": "amd-studio-features",
    }
    body.update(over)
    return body


def run_training(ctx, name, body, timeout_s = 2400, sample_hw = True):
    """Start a run, poll to a terminal phase, sample hardware and offload state while it runs."""
    rec = {"request": {k: v for k, v in body.items() if k != "local_datasets"}}
    mark = ctx.log_size()
    code, started = ctx.post("/api/train/start", body, timeout = 300)
    rec["start_http"] = code
    rec["start"] = started if isinstance(started, dict) else str(started)[:1500]
    if code != 200 or not isinstance(started, dict) or started.get("status") == "error":
        rec["phase"] = "start_refused"
        rec["log"] = grep(ctx.log_since(mark), r"error|refus|not supported|fp8|int8|offload|Traceback", 40)
        return rec
    t0 = time.time()
    st, hw, off = {}, [], []
    while time.time() - t0 < timeout_s:
        if not ctx.alive():
            rec["server_died"] = True
            break
        c, st = ctx.get("/api/train/status", timeout = 60)
        st = st if isinstance(st, dict) else {}
        if sample_hw and len(hw) < 40:
            c2, h = ctx.get("/api/train/hardware", timeout = 60)
            if c2 == 200:
                hw.append(h)
            c3, o = ctx.get("/api/train/offload", timeout = 60)
            if c3 == 200 and isinstance(o, dict) and o.get("active"):
                off.append(o)
        if st.get("phase") in ("completed", "error", "stopped"):
            break
        time.sleep(5)
    rec["seconds"] = round(time.time() - t0)
    rec["phase"] = st.get("phase")
    rec["message"] = str(st.get("message") or "")[:1500]
    rec["error"] = str(st.get("error") or "")[:3000]
    d = st.get("details") or {}
    rec["details"] = {k: d.get(k) for k in list(d)[:60]}
    hist = (st.get("metric_history") or {}).get("loss") or []
    rec["losses"] = hist[:200]
    rec["output_dir"] = d.get("output_dir")
    peak = None
    for h in hw:
        txt = json.dumps(h)
        for m in re.finditer(r'"(?:vram_used_gb|memory_used_gb|used_gb)"\s*:\s*([0-9.]+)', txt):
            peak = max(peak or 0, float(m.group(1)))
    rec["hw_samples"] = len(hw)
    rec["hw_first"] = hw[0] if hw else None
    rec["hw_peak_used_gb"] = peak
    rec["offload_samples"] = off[-3:]
    rec["offload_active"] = bool(off)
    od = rec["output_dir"]
    if od and os.path.isdir(od):
        rec["output_files"] = sorted(os.listdir(od))[:40]
        rp = Path(od) / "unsloth_gguf_lora.json"
        if rp.is_file():
            rec["gguf_lora_record"] = json.loads(rp.read_text(encoding = "utf-8"))
    txt = ctx.log_since(mark)
    rec["log"] = grep(txt, r"int8|fp8|float8|offload|block swap|disk|spill|ROCm|hip|gfx|Traceback|Error|refus|warn", 60)
    rec["traceback_in_log"] = "Traceback (most recent call last)" in txt
    return rec


def wait_loaded(ctx, before = None, want_lora = None, timeout = 900):
    t0, st = time.time(), {}
    while time.time() - t0 < timeout:
        c, st = ctx.get("/api/inference/status", timeout = 60)
        st = st if isinstance(st, dict) else {}
        if st.get("active_model") and not st.get("loading"):
            if (before is None or st.get("model_identifier") != before) and (
                    want_lora is None or bool(st.get("gguf_lora")) == want_lora):
                break
        time.sleep(3)
    return {k: st.get(k) for k in ("active_model", "is_gguf", "gguf_lora", "model_identifier", "gguf_variant",
                                   "loading", "backend", "gpu_layers", "n_gpu_layers", "device")}


def chat(ctx, label, load_body):
    rec = {"load": {k: v for k, v in load_body.items()}}
    mark = ctx.log_size()
    _, before = ctx.get("/api/inference/status")
    before = before.get("model_identifier") if isinstance(before, dict) else None
    code, body = ctx.post("/api/inference/load", load_body, timeout = 1200)
    rec["load_http"] = code
    if code != 200:
        rec["load_error"] = str(body)[:1500]
        return rec
    rec["status"] = wait_loaded(ctx)
    code, resp = ctx.post("/v1/chat/completions", {
        "model": "default", "messages": [{"role": "user", "content": QUESTION}], "max_tokens": 80,
        "temperature": 0.0, "seed": 3407, "enable_thinking": False}, timeout = 600)
    rec["chat_http"] = code
    text = ""
    if code == 200 and isinstance(resp, dict):
        text = ((resp.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
    else:
        rec["chat_error"] = str(resp)[:800]
    rec["reply"] = text[:500]
    rec["has_answer"] = bool(ANSWER_RE.search(text))
    log = ctx.log_since(mark)
    rec["device_lines"] = grep(log, r"load_tensors:|ggml_(cuda|vulkan|hip)_init|ROCm\d|Vulkan\d|found \d+ (ROCm|Vulkan|CUDA)|"
                                    r"using device|offloaded \d+/\d+ layers|lora", 30)
    rec["rocm_used"] = bool(re.search(r"ROCm\d+ model buffer size|offloaded .* to GPU", log)) and not re.search(
        r"Vulkan\d+ model buffer size", log)
    rec["vulkan_seen"] = bool(re.search(r"Vulkan\d", log))
    return rec


def export_lora_gguf(ctx, output_dir):
    rec = {}
    code, body = ctx.post("/api/export/load-checkpoint", {"checkpoint_path": output_dir, "max_seq_length": 512},
                          timeout = 1800)
    rec["load_checkpoint"] = [code, str(body)[:800]]
    if code != 200:
        return rec
    _, st0 = ctx.get("/api/export/status")
    seq0 = st0.get("last_op_seq", -1) if isinstance(st0, dict) else -1
    code, body = ctx.post("/api/export/export/lora", {"save_directory": "amd_gguf_lora", "push_to_hub": False,
                                                       "gguf": True, "gguf_outtype": "q8_0"}, timeout = 1800)
    rec["export_http"] = code
    rec["export_resp"] = body if isinstance(body, dict) else str(body)[:1500]
    t0, st = time.time(), {}
    while time.time() - t0 < 1500:
        _, st = ctx.get("/api/export/status")
        st = st if isinstance(st, dict) else {}
        if isinstance(st.get("last_op_seq"), int) and st["last_op_seq"] > seq0 and not st.get("is_export_active"):
            break
        if code == 200 and not st.get("is_export_active") and st.get("last_op_status"):
            break
        time.sleep(5)
    rec["status"] = {k: st.get(k) for k in ("last_op_status", "last_op_error", "last_op_output_path", "last_op_seq")}
    roots = [Path(p) for p in (st.get("last_op_output_path"), (body or {}).get("details", {}).get("output_path")
                               if isinstance(body, dict) and isinstance(body.get("details"), dict) else None) if p]
    roots.append(ctx.home / "exports")
    ggufs = []
    for r in roots:
        if r.is_dir():
            ggufs += [str(p) for p in r.rglob("*.gguf")]
        elif r.is_file() and r.suffix == ".gguf":
            ggufs.append(str(r))
    rec["ggufs"] = sorted(set(ggufs))[:10]
    rec["export_dir"] = str(roots[0]) if roots and roots[0].exists() else None
    ctx.post("/api/export/cleanup", {}, timeout = 300)
    return rec


def plan(ctx, **over):
    body = {"model_name": ST_REPO, "training_type": "LoRA/QLoRA", "batch_size": 2, "max_seq_length": 512,
            "lora_r": 16, "gradient_checkpointing": "unsloth"}
    body.update(over)
    code, resp = ctx.post("/api/train/parallel/plan", body, timeout = 300)
    if not isinstance(resp, dict):
        return {"http": code, "resp": str(resp)[:800]}
    keep = {k: resp.get(k) for k in ("mode", "error", "warnings", "warning", "offload_layers", "fits", "required_gb",
                                     "available_gb", "notes")}
    keep["http"] = code
    keep["keys"] = sorted(resp)[:50]
    return keep


# ---------------------------------------------------------------------- UI (best effort, never gates a cell)
class UI:
    def __init__(self, ctx):
        self.ctx, self.err, self.pw, self.browser, self.page = ctx, None, None, None, None
        self.shots = []

    def setup(self):
        ctx = self.ctx
        bp = ctx.home.parent / "pw_browsers"
        os.environ["PLAYWRIGHT_BROWSERS_PATH"] = str(bp)
        try:
            import playwright  # noqa: F401
        except ImportError:
            r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "playwright"], capture_output = True,
                               text = True, timeout = 900)
            if r.returncode:
                self.err = "pip install playwright: " + (r.stderr or r.stdout)[-600:]
                return False
        r = subprocess.run([sys.executable, "-m", "playwright", "install", "chromium"], capture_output = True,
                           text = True, timeout = 1200)
        if r.returncode:
            self.err = "playwright install chromium: " + (r.stderr or r.stdout)[-600:]
            return False
        try:
            from playwright.sync_api import sync_playwright
            self.pw = sync_playwright().start()
            self.browser = self.pw.chromium.launch(headless = True)
            return True
        except Exception as e:  # noqa: BLE001
            self.err = f"chromium launch: {type(e).__name__}: {str(e)[:800]}"
            return False

    def open(self):
        ctx = self.ctx
        if self.page is not None:
            try:
                self.page.context.close()
            except Exception:  # noqa: BLE001
                pass
        seed = {"unsloth_auth_token": ctx.token, "unsloth_auth_refresh_token": ctx.refresh or ""}
        js = "(() => { const s = %s; for (const k of Object.keys(s)) { try { localStorage.setItem(k, s[k]); } " \
             "catch (e) {} } })();" % json.dumps(seed)
        c = self.browser.new_context(viewport = {"width": 1440, "height": 1000})
        c.add_init_script(js)
        self.page = c.new_page()
        self.page.set_default_timeout(30000)

    def shot(self, name, full = False):
        p = self.ctx.shots / f"{name}.png"
        try:
            self.page.screenshot(path = str(p), full_page = full)
            self.shots.append(p.name)
        except Exception as e:  # noqa: BLE001
            self.ctx.log(f"screenshot {name} failed: {e}")
        return p.name

    def goto(self, route):
        self.page.goto(self.ctx.base + route, wait_until = "domcontentloaded")
        time.sleep(6)
        self.dismiss()

    def dismiss(self):
        pg = self.page
        for label in ("Skip tour", "Skip", "Got it", "Close", "Dismiss", "Not now", "Maybe later"):
            try:
                b = pg.get_by_role("button", name = label, exact = True)
                if b.count() and b.first.is_visible():
                    b.first.click(timeout = 3000)
                    time.sleep(0.5)
            except Exception:  # noqa: BLE001
                pass
        try:
            pg.keyboard.press("Escape")
        except Exception:  # noqa: BLE001
            pass

    def text(self):
        try:
            return self.page.inner_text("body")[:30000]
        except Exception:  # noqa: BLE001
            return ""

    def hardware_panel(self):
        facts = {}
        self.goto("/chat")
        pg = self.page
        try:
            pg.get_by_text("Settings", exact = True).first.click(timeout = 10000)
        except Exception:  # noqa: BLE001
            try:
                pg.locator("[aria-label*=Settings i], [data-tour*=settings]").first.click(timeout = 10000)
            except Exception as e:  # noqa: BLE001
                facts["settings_open_error"] = str(e)[:300]
        time.sleep(2)
        for nm in ("System", "Resources", "Hardware"):
            try:
                el = pg.get_by_role("dialog").get_by_text(nm, exact = True)
                if el.count():
                    el.first.click(timeout = 8000)
                    facts["settings_tab"] = nm
                    break
            except Exception as e:  # noqa: BLE001
                facts[f"tab_{nm}_error"] = str(e)[:200]
        t0 = time.time()
        while time.time() - t0 < 90 and re.search(r"Checking for GPUs|Loading\.\.\.", self.text()):
            time.sleep(3)
        time.sleep(2)
        facts["shot"] = self.shot("hw_settings_resources")
        t = self.text()
        facts["gpu_lines"] = grep(t, r"Radeon|AMD|gfx|GPU|VRAM|ROCm|Vulkan|GB", 30)
        return facts

    def pick_train_model(self, repo):
        """Train page picker, On Device tab, search, click the row (as a user who downloaded the model)."""
        pg = self.page
        self.goto("/studio")
        for role in ("tab", "button", "link"):
            try:
                c = pg.get_by_role(role, name = re.compile(r"^\s*Configure\s*$"))
                if c.count():
                    c.first.click(timeout = 5000)
                    time.sleep(2)
                    break
            except Exception:  # noqa: BLE001
                continue
        try:
            if not pg.locator('button[data-tour="studio-model-picker"]').count():
                pg.get_by_text("Configure", exact = True).first.click(timeout = 5000)
                time.sleep(2)
        except Exception:  # noqa: BLE001
            pass
        pg.locator('button[data-tour="studio-model-picker"]').first.click(timeout = 30000)
        time.sleep(1.5)
        try:
            pg.get_by_role("tab", name = "On Device").first.click(timeout = 8000)
        except Exception:  # noqa: BLE001
            pg.get_by_text("On Device", exact = True).first.click(timeout = 8000)
        time.sleep(1.5)
        box = pg.locator("input[placeholder*='Search' i]").first
        box.fill(repo.split("/")[-1])
        time.sleep(2.5)
        rows = pg.locator("button").filter(has_text = repo)
        if not rows.count():
            rows = pg.locator("[role=option], button").filter(has_text = repo.split("/")[-1])
        rows.first.click(timeout = 20000)
        time.sleep(5)
        self.dismiss()

    def open_memory_tab(self):
        """Parameters: Advanced mode, then the Training Hyperparameters 'Memory' tab, scrolled into view."""
        pg = self.page
        for attempt in range(2):
            t = pg.get_by_role("tab", name = re.compile(r"^\s*Memory\s*$", re.I))
            if t.count():
                t.first.scroll_into_view_if_needed(timeout = 5000)
                t.first.click(timeout = 5000)
                time.sleep(1.5)
                try:
                    pg.evaluate("(e) => e.scrollIntoView({block: 'start'})", t.first.element_handle())
                    pg.mouse.wheel(0, -120)
                except Exception:  # noqa: BLE001
                    pass
                time.sleep(1)
                return "Memory"
            for role in ("tab", "button", "radio"):
                try:
                    b = pg.get_by_role(role, name = re.compile(r"^\s*Advanced\s*$"))
                    if b.count():
                        b.first.scroll_into_view_if_needed(timeout = 5000)
                        b.first.click(timeout = 5000)
                        break
                except Exception:  # noqa: BLE001
                    continue
            time.sleep(1.5)
        return None

    def train_page_gguf(self):
        facts = {}
        self.pick_train_model(GGUF_REPO)
        facts["picked_shot"] = self.shot("train_gguf_selected", full = True)
        facts["gguf_lines"] = grep(self.text(), r"GGUF|Q4_K_M|quant", 12)
        facts["memory_tab"] = self.open_memory_tab()
        pg = self.page
        facts["int8_control"] = pg.locator('[data-testid="gguf-int8-base"]').count()
        facts["fp8_control"] = pg.locator('[data-testid="lora-base-precision"]').count()
        facts["offload_text"] = grep(self.text(), r"Offload", 6)
        facts["memory_shot"] = self.shot("train_gguf_memory_tab")
        facts["int8_refusal_text"] = grep(self.text(), r"int8_lora|refused|NVIDIA GPU|CUDA", 4)
        if facts["int8_control"]:
            try:
                pg.locator('[data-testid="gguf-int8-base"]').first.click(timeout = 5000)
                time.sleep(1)
                facts["int8_options"] = [[o.inner_text(), o.get_attribute("data-disabled"), o.get_attribute("title")]
                                         for o in pg.locator("[role=option]").all()][:8]
                self.shot("train_gguf_int8_open")
                pg.keyboard.press("Escape")
            except Exception as e:  # noqa: BLE001
                facts["int8_open_error"] = str(e)[:300]
        return facts

    def train_page_st(self):
        facts = {}
        self.pick_train_model(ST_REPO)
        facts["memory_tab"] = self.open_memory_tab()
        pg = self.page
        facts["fp8_control"] = pg.locator('[data-testid="lora-base-precision"]').count()
        facts["offload_text"] = grep(self.text(), r"Offload|layers", 8)
        facts["warning_text"] = grep(self.text(), r"overflow|does not fit|won't fit|exceed|spill|not enough", 8)
        facts["memory_shot"] = self.shot("train_st_memory_tab")
        if facts["fp8_control"]:
            try:
                pg.locator('[data-testid="lora-base-precision"]').first.click(timeout = 5000)
                time.sleep(1)
                facts["fp8_options"] = [[o.inner_text(), o.get_attribute("data-disabled"), o.get_attribute("title")]
                                        for o in pg.locator("[role=option]").all()][:10]
                self.shot("train_st_precision_open")
                pg.keyboard.press("Escape")
            except Exception as e:  # noqa: BLE001
                facts["fp8_open_error"] = str(e)[:300]
        return facts

    def ui_start_gguf(self, steps):
        """Start the GGUF run from the Train page: dataset upload, max steps, Start training."""
        facts = {}
        pg = self.page
        self.pick_train_model(GGUF_REPO)
        fin = pg.locator("input[type=file]").first
        fin.set_input_files(str(self.ctx.dataset))
        time.sleep(5)
        nums = pg.locator("input[type=number]")
        vals = [nums.nth(i).input_value() for i in range(nums.count())]
        facts["number_inputs"] = vals
        idx = next((i for i, v in enumerate(vals) if v in ("60", "30")), None)
        if idx is None:
            raise RuntimeError(f"no Max Steps input showing 60 or 30: {vals}")
        nums.nth(idx).fill(str(steps))
        nums.nth(idx).blur()
        time.sleep(3)
        facts["config_shot"] = self.shot("train_gguf_ui_config", full = True)
        btn = pg.get_by_role("button", name = re.compile(r"^Start training", re.I)).first
        t0 = time.time()
        while time.time() - t0 < 180 and not btn.is_enabled():
            time.sleep(2)
        btn.click(timeout = 10000)
        time.sleep(3)
        self.dismiss()
        facts["clicked"] = True
        return facts

    def finished_shot(self, name):
        try:
            self.goto("/studio")
            time.sleep(4)
            return {"shot": self.shot(name, full = True), "lines": grep(self.text(), r"complet|loss|step", 10)}
        except Exception as e:  # noqa: BLE001
            return {"error": str(e)[:300]}

    def close(self):
        for f in (lambda: self.browser.close(), lambda: self.pw.stop()):
            try:
                f()
            except Exception:  # noqa: BLE001
                pass


def safe(obs, key, fn, ctx):
    try:
        obs[key] = fn()
    except Exception as e:  # noqa: BLE001
        obs[key] = {"exception": f"{type(e).__name__}: {e}", "tb": traceback.format_exc()[-2000:]}
        ctx.log(f"{key} raised {type(e).__name__}: {e}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True)
    ap.add_argument("--out", required = True, type = Path)
    ap.add_argument("--port", type = int, default = 8977)
    ap.add_argument("--steps", type = int, default = 24)
    ap.add_argument("--cells", default = "gguf,int8,offload,ssd,fp8")
    ap.add_argument("--no-ui", action = "store_true")
    ap.add_argument("--all-states", action = "store_true")
    args = ap.parse_args()
    args.out = args.out.resolve()
    obs: dict = {"state": args.state, "platform": sys.platform}

    def dump():
        args.out.write_text(json.dumps(obs, indent = 2, default = str), encoding = "utf-8")

    if args.state != "head" and not args.all_states:
        obs["_skipped"] = ["studio journey (runs at head only: this checks main, not a change)"]
        dump()
        return 0
    ctx = Ctx(args)
    cells = [c.strip() for c in args.cells.split(",") if c.strip()]
    obs["studio_home"] = str(ctx.home)
    obs["python"] = sys.executable
    safe(obs, "env", lambda: env_facts(ctx), ctx)
    dump()
    safe(obs, "download", lambda: download(ctx), ctx)
    ctx.dataset = dataset_path(ctx)
    err = ctx.start()
    obs["studio_start_error"] = err
    dump()
    if err:
        obs["server_log_tail"] = ctx.log_since(max(0, ctx.log_size() - 6000))
        dump()
        ctx.stop()
        return 0
    try:
        _, sysinfo = ctx.get("/api/system")
        t0 = time.time()
        while isinstance(sysinfo, dict) and "lora_precision_support" in sysinfo and \
                sysinfo.get("lora_precision_support") is None and time.time() - t0 < 400:
            time.sleep(5)
            _, sysinfo = ctx.get("/api/system")
        obs["lora_precision_wait_s"] = round(time.time() - t0)
        obs["system"] = {k: (sysinfo or {}).get(k) for k in ("device_backend", "gpu", "status", "platform",
                                                             "checkpoint_quant_formats", "int8_full_finetuning",
                                                             "lora_precision_support")} \
            if isinstance(sysinfo, dict) else str(sysinfo)[:500]
        _, health = ctx.get("/api/health")
        obs["health"] = {k: (health or {}).get(k) for k in ("device", "device_type", "chat_only", "chat_only_reason",
                                                            "trains_on_cpu", "version")} \
            if isinstance(health, dict) else str(health)[:300]
        _, hw = ctx.get("/api/train/hardware")
        obs["train_hardware"] = hw
        safe(obs, "llama_cpp", lambda: llama_devices(ctx), ctx)
        dump()

        ui = None
        if not args.no_ui:
            ui = UI(ctx)
            ok = ui.setup()
            obs["ui_ready"] = ok
            obs["ui_error"] = ui.err
            if ok:
                ui.open()
                safe(obs, "ui_hardware", ui.hardware_panel, ctx)
                safe(obs, "ui_train_gguf", ui.train_page_gguf, ctx)
                safe(obs, "ui_train_st", ui.train_page_st, ctx)
            else:
                ui = None
            dump()

        obs["plans"] = {}
        safe(obs["plans"], "st_auto", lambda: plan(ctx, offload_layers = "auto"), ctx)
        safe(obs["plans"], "st_unset", lambda: plan(ctx), ctx)
        safe(obs["plans"], "st_off", lambda: plan(ctx, offload_layers = 0), ctx)
        safe(obs["plans"], "gguf_auto", lambda: plan(ctx, model_name = GGUF_REPO, model_format = "gguf",
                                                     gguf_variant = GGUF_QUANT, offload_layers = "auto",
                                                     load_in_4bit = False), ctx)
        dump()
        obs["cells"] = {}
        C = obs["cells"]

        if "gguf" in cells:
            gb = base_body(ctx, model_name = GGUF_REPO, model_format = "gguf", gguf_variant = GGUF_QUANT,
                           load_in_4bit = False, gguf_int8_base = "off", offload_layers = "auto")
            rec = None
            if ui is not None:
                # The Train page start: then follow the run the page started.
                try:
                    obs["ui_gguf_start"] = ui.ui_start_gguf(args.steps)
                    time.sleep(5)
                    _, st = ctx.get("/api/train/status")
                    if isinstance(st, dict) and st.get("phase") not in (None, "idle"):
                        rec = {"ui_started": True}
                        mark = ctx.log_size()
                        t0 = time.time()
                        while time.time() - t0 < 2400:
                            _, st = ctx.get("/api/train/status")
                            st = st if isinstance(st, dict) else {}
                            if st.get("phase") in ("completed", "error", "stopped"):
                                break
                            time.sleep(5)
                        d = st.get("details") or {}
                        rec.update(phase = st.get("phase"), message = str(st.get("message") or "")[:1500],
                                   error = str(st.get("error") or "")[:3000],
                                   losses = ((st.get("metric_history") or {}).get("loss") or [])[:200],
                                   output_dir = d.get("output_dir"), seconds = round(time.time() - t0),
                                   details = {k: d.get(k) for k in list(d)[:60]})
                        txt = ctx.log_since(mark)
                        rec["log"] = grep(txt, r"int8|gguf|offload|ROCm|Traceback|Error|warn", 40)
                        rec["traceback_in_log"] = "Traceback (most recent call last)" in txt
                        od = rec["output_dir"]
                        if od and os.path.isdir(od):
                            rec["output_files"] = sorted(os.listdir(od))[:40]
                            rp = Path(od) / "unsloth_gguf_lora.json"
                            if rp.is_file():
                                rec["gguf_lora_record"] = json.loads(rp.read_text(encoding = "utf-8"))
                    else:
                        obs["ui_gguf_start"]["status_after_click"] = st
                except Exception as e:  # noqa: BLE001
                    obs["ui_gguf_start"] = {"exception": f"{type(e).__name__}: {e}"[:800]}
                    if ui is not None:
                        ui.shot("train_gguf_ui_start_failed", full = True)
            if rec is None:
                rec = run_training(ctx, "gguf", gb)
                rec["ui_started"] = False
            C["gguf"] = rec
            dump()
            if ui is not None:
                obs["ui_gguf_finished"] = ui.finished_shot("train_gguf_finished")
            od = rec.get("output_dir")
            if rec.get("phase") == "completed" and od:
                safe(rec, "chat_base", lambda: chat(ctx, "base", {"model_path": GGUF_REPO, "gguf_variant": GGUF_QUANT,
                                                                  "max_seq_length": 2048}), ctx)
                safe(rec, "chat_run_lora", lambda: chat(ctx, "run_lora", {"model_path": od, "max_seq_length": 2048}),
                     ctx)
                ctx.post("/api/inference/unload", {}, timeout = 120)
                safe(rec, "export", lambda: export_lora_gguf(ctx, od), ctx)
                exp = rec.get("export") or {}
                target = exp.get("export_dir") or next(iter(exp.get("ggufs") or []), None)
                if target:
                    safe(rec, "chat_export_lora", lambda: chat(ctx, "export_lora", {"model_path": target,
                                                                                    "max_seq_length": 2048}), ctx)
                if ui is not None:
                    try:
                        ui.goto("/chat")
                        obs["ui_chat_shot"] = ui.shot("chat_after_lora")
                    except Exception as e:  # noqa: BLE001
                        obs["ui_chat_shot"] = str(e)[:200]
                ctx.post("/api/inference/unload", {}, timeout = 120)
            dump()

        if "int8" in cells:
            C["int8"] = run_training(ctx, "int8", base_body(
                ctx, model_name = GGUF_REPO, model_format = "gguf", gguf_variant = GGUF_QUANT, load_in_4bit = False,
                gguf_int8_base = "on", offload_layers = "auto"))
            if ui is not None:
                obs["ui_int8_finished"] = ui.finished_shot("train_int8_finished")
            dump()

        if "offload" in cells:
            C["offload"] = run_training(ctx, "offload", base_body(ctx, model_name = ST_REPO, offload_layers = "auto"))
            if ui is not None:
                obs["ui_offload_finished"] = ui.finished_shot("train_offload_finished")
            C["offload_explicit"] = run_training(ctx, "offload_explicit", base_body(
                ctx, model_name = ST_REPO, offload_layers = 8, max_steps = 8))
            dump()

        if "fp8" in cells:
            C["fp8_lora"] = run_training(ctx, "fp8_lora", base_body(
                ctx, model_name = ST_REPO, load_in_4bit = False, lora_base_precision = "fp8_lora", max_steps = 10))
            C["fp8"] = run_training(ctx, "fp8", base_body(
                ctx, model_name = ST_REPO, load_in_4bit = False, lora_base_precision = "fp8", max_steps = 10))
            if ui is not None:
                obs["ui_fp8_finished"] = ui.finished_shot("train_fp8_after")
            dump()

        if "ssd" in cells:
            explicit = C.get("offload_explicit") or {}
            if explicit.get("offload_active") or explicit.get("phase") == "completed" and explicit.get("offload_samples"):
                ctx.stop()
                if ui is not None:
                    ui.close()
                    ui = None
                spill = ctx.home.parent / "spill"
                spill.mkdir(exist_ok = True)
                err = ctx.start({"UNSLOTH_OFFLOAD_HOST_LIMIT": "64MB", "UNSLOTH_OFFLOAD_DISK_DIR": str(spill)})
                if err:
                    C["ssd"] = {"phase": "studio_restart_failed", "error": err}
                else:
                    C["ssd"] = run_training(ctx, "ssd", base_body(ctx, model_name = ST_REPO, offload_layers = 8,
                                                                  max_steps = 10))
                    C["ssd"]["spill_dir"] = str(spill)
            else:
                C["ssd"] = {"phase": "not_run", "why": "explicit offload_layers did not swap on this GPU, so there is "
                                                      "no host tier to spill to disk from"}
            dump()
        if ui is not None:
            obs["ui_shots"] = ui.shots
            ui.close()
    finally:
        obs["server_log_tail"] = ctx.log_since(max(0, ctx.log_size() - 8000))[-8000:]
        ctx.stop()
        try:
            (ctx.out_dir / "studio_server.scrubbed.log").write_text(ctx.log_since(0)[-3_000_000:], encoding = "utf-8")
        except Exception:  # noqa: BLE001
            pass
        dump()
    return 0


if __name__ == "__main__":
    sys.exit(main())
