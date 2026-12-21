import argparse, hashlib, json, os, signal, socket, subprocess, sys, time
from pathlib import Path
from types import SimpleNamespace
from urllib.request import Request, urlopen

parser = argparse.ArgumentParser()
parser.add_argument("--state")
parser.add_argument("--size", default="small")
parser.add_argument("--checkout")
parser.add_argument("--out")
parser.add_argument("--check", action="store_true")
args = parser.parse_args()
if args.check:
    sys.exit()

from huggingface_hub import snapshot_download

sys.path.insert(0, str(Path(args.checkout).resolve() / "studio"))
import install_llama_prebuilt as pre

work = Path(os.environ["AMD_CI_WORK"]) / "hopmodel"
work.mkdir(exist_ok=True)

sys.path[:0] = [
    str(Path(args.checkout).resolve() / p)
    for p in ("studio/backend/tests", "studio/backend", "tests/_shared")
]
try:
    import pytest
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "pytest"], check=True)
from core.inference import llama_cpp, tools

if args.state == "merge":
    Path(args.out).write_text(
        json.dumps(dict(mode="skipped integration recovery", _skipped=True))
    )
    sys.exit()
tag = "b13171-mix-036ab38"
archive = work / "app.tar.gz"
if not archive.exists():
    url = f"https://github.com/unslothai/llama.cpp/releases/download/{tag}/app-{tag}-linux-x64-rocm-gfx1151.tar.gz"
    subprocess.run(
        ["curl", "-fsSL", "--retry", "3", "--max-time", "240", "-o", str(archive), url],
        check=True,
    )
assert (
    hashlib.sha256(archive.read_bytes()).hexdigest()
    == "b65c9a99c0a77f83ad789ae38098bce6f7d6ac43f029234974482fe2fd7ceb4b"
)
if not list(work.rglob("llama-server")):
    subprocess.run(["tar", "-xzf", str(archive), "-C", str(work)], check=True)
server = next(work.rglob("llama-server"))
env = pre.binary_env(
    server, server.parent, SimpleNamespace(is_linux=True, is_windows=False)
)
devices = subprocess.check_output(
    [str(server), "--list-devices"], stderr=subprocess.STDOUT, env=env, text=True
)
print(devices, flush=True)
MODELS = {
    "gemma": ("gemma-4-E2B-it", "0314792d7f1f7e229411f620751375812bb9faf2"),
    "q35": ("Qwen3.5-4B-MTP", "86835bf9949e4d14d6860f7910b1340ad4f271a9"),
    "q4": ("Qwen4-35B-A3B", "3260a77d6f04ad2a5b227b1915b6a1d148140fad"),
    "muse": ("Muse-Glimmer-1.5-30B", "ed6648bec6218743a833b54606b4ab8a6fce0d87"),
    "nemo": (
        "NemoChonk-Nano-95B-A7B-Preview",
        "230bd63684ec5070de38c6feecec8ce2767de429",
    ),
    "q38": ("Qwen3.8-27B", "4af51b3542f775b0a8e4b310bfb3f17e01c306c9"),
}
name, rev = MODELS[args.size]
model = Path(
    snapshot_download(
        f"unsloth/{name}-GGUF",
        revision=rev,
        allow_patterns=["*UD-Q4_K_XL*.gguf"],
        local_dir=work / args.size,
        token=False,
    )
)
fit = (
    ["--fit", "on", "--fit-target", "1600"]
    if args.size in ("muse", "q38")
    else ["-ngl", "999"]
)


from urllib.error import HTTPError
import inspect, re

rows = []
for width in (2048, 4096, 8192):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    log = work / "llama.log"
    with log.open("w") as f:
        proc = subprocess.Popen(
            [
                str(server),
                "-m",
                str(sorted(model.rglob("*.gguf"))[0]),
                "-c",
                str(width),
                "-np",
                "1",
                "-lv",
                "4",
                *fit,
                "--port",
                str(port),
                "--jinja",
                "--alias",
                "local",
            ],
            env=env,
            stdout=f,
            stderr=subprocess.STDOUT,
            preexec_fn=os.setsid,
        )
        try:
            for _ in range(240):
                if proc.poll() is not None:
                    raise RuntimeError("server failed")
                try:
                    with urlopen(url + "/health", timeout=2) as resp:
                        if resp.status == 200:
                            break
                except OSError:
                    time.sleep(1)
            else:
                raise RuntimeError("server timeout")
            gpu = [
                l
                for l in log.read_text(errors="replace").splitlines()
                if "offloaded" in l or "ROCm0" in l
            ]
            print("GPU", gpu, flush=True)

            def send(path, body):
                req = Request(
                    url + path,
                    data=json.dumps(body).encode(),
                    headers={"Content-Type": "application/json"},
                )
                with urlopen(req, timeout=480) as r:
                    content, usage = [], {}
                    for line in r:
                        if not line.startswith(b"data:"):
                            continue
                        if line[5:].strip() == b"[DONE]":
                            break
                        event = json.loads(line[5:])
                        if event.get("error"):
                            if "context" in str(event["error"]).lower():
                                return 400, "", {}
                            raise ValueError(event["error"])
                        usage = event.get("usage") or usage
                        for choice in event.get("choices", []):
                            content.append(choice.get("delta", {}).get("content") or "")
                    assert "prompt_tokens" in usage
                    return 200, "".join(content), usage

            backend = llama_cpp.LlamaCppBackend(manages_processes=False)
            backend._process = proc
            backend._healthy = True
            backend._port = port
            backend._api_key = None
            backend._effective_context_length = width
            opts = {"enable_thinking": False}
            columns = [
                "<tr><td>Invoice %04d</td><td>$%d</td></tr>\n" % (i, i * 7)
                for i in range(600)
            ]
            for kind, ending in [
                (
                    "sum",
                    "<script>\nfunction total(items) {\n  return items.reduce((sum, item) => sum + item.",
                ),
                ("table", ""),
                ("close", "<footer>Invoices reconciled</footer>\n</bo"),
                ("control", ""),
            ]:
                schemas = [tools.WEB_SEARCH_TOOL] if kind == "sum" else None

                def count(m):
                    return backend.count_chat_tokens(
                        m,
                        tools=schemas,
                        strict=True,
                        chat_template_kwargs=opts,
                        continue_final_message=True,
                    )

                def render(n):
                    return [
                        dict(
                            role="user",
                            content="Write one HTML document with a table of invoices, then a short footer and closing tags. No Markdown. Finish at </html>.",
                        ),
                        dict(
                            role="assistant",
                            content="<!DOCTYPE html>\n<html><body><h1>Invoice history</h1>\n<table>\n"
                            + "".join(columns[:n])
                            + "</table>\n"
                            + ending,
                        ),
                    ]

                lo, hi = 1, len(columns)
                while lo < hi and kind != "control":
                    mid = (lo + hi) // 2
                    if count(render(mid)) < width:
                        lo = mid + 1
                    else:
                        hi = mid
                before = render(lo)
                fn = llama_cpp._fit_with_instruction_pins
                extra = (
                    dict(continue_final_message=True)
                    if "continue_final_message" in inspect.signature(fn).parameters
                    else {}
                )
                fitted, report = fn(
                    before,
                    context_length=width,
                    max_tokens=width,
                    count_tokens=count,
                    keeps_boundary=True,
                    **extra,
                )
                req = dict(
                    model="local",
                    messages=fitted,
                    chat_template_kwargs=opts,
                    seed=3407,
                    temperature=0,
                    stream=True,
                    stream_options={"include_usage": True},
                    max_tokens=128,
                    continue_final_message=True,
                    add_generation_prompt=False,
                )
                if schemas:
                    req["tools"] = schemas
                try:
                    status, suffix, usage = send("/v1/chat/completions", req)
                except HTTPError as exc:
                    error = exc.read().decode()
                    if exc.code != 400 or "context" not in error.lower():
                        raise
                    status = 400
                    suffix = ""
                    usage = {}
                joined = before[-1]["content"] + suffix
                row = dict(
                    model=args.size,
                    width=width,
                    case=kind,
                    status=status,
                    before=count(before),
                    after=count(fitted),
                    usage=usage,
                    closed=bool(re.search(r"</body>\s*</html>\s*$", joined, re.I))
                    and joined.count("<script>") == joined.count("</script>")
                    and joined.count("<!DOCTYPE html>") == 1,
                    projected=bool((report or {}).get("continuation_trimmed")),
                    suffix=suffix,
                    prefix=joined.startswith("<!DOCTYPE html>"),
                    same=fitted == before,
                    gpu=any("offloaded" in line for line in gpu),
                )
                rows.append(row)
                print("RESULT", row, flush=True)
                Path(args.out).write_text(json.dumps(dict(gpu=gpu, rows=rows)))
            backend._process = None
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(20)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
            print(log.read_text(errors="replace")[-1300:])
