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
from core.inference import tools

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
        local_dir=work / "model",
        token=False,
    )
)
fit = (
    ["--fit", "on", "--fit-target", "1600"]
    if args.size in ("muse", "q38")
    else ["-ngl", "999"]
)


from unittest.mock import patch
from types import SimpleNamespace

try:
    import ddgs
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "ddgs==9.14.4"], check=True)
sources = [
    (
        "port",
        "Which berth is assigned to ferry D8 in the updated notice?",
        "Berth 28",
        "Ferry D8 is reassigned to Berth 28 today.",
    ),
    (
        "rail",
        "When does the Green line reopen?",
        "14:17",
        "The Green line will reopen at 14:17 local time.",
    ),
    (
        "event",
        "What is the revised room for the library talk?",
        "Mica 6",
        "The library talk has moved to Mica 6.",
    ),
    (
        "short",
        "What code is on the replacement bus timetable?",
        "KQ73",
        "Use replacement bus timetable KQ73 for travel today.",
    ),
]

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
                    return json.load(r)

            for key, question, answer, notice in sources:
                query = "Eastgate " + question
                body = "Eastgate has local public transport. "
                if key != "short":
                    body += " ".join(
                        f"Section {i} describes the historical layout of the Eastgate district and local buildings."
                        for i in range(170)
                    )
                wiki = dict(
                    title="Eastgate",
                    href="https://en.wikipedia.org/wiki/Eastgate",
                    body=body,
                )
                live = dict(
                    title="Service updates",
                    href="https://eastgate.example/notice",
                    body=notice,
                )
                turns = [[wiki, live]] if key == "event" else [[wiki], [live]]
                with patch.object(
                    tools, "_ddgs_text", side_effect=turns
                ) as search, patch.object(tools, "_wikipedia_search", return_value=[]):
                    text = tools.execute_tool(
                        "web_search",
                        {"query": query},
                        context_tokens=width,
                        result_budget_tokens=width // 2,
                    )
                    assert (
                        search.call_count == len(turns) and "Eastgate has" in text
                    ), text[:300]
                history = [
                    dict(
                        role="user",
                        content=question
                        + " Use only the supplied Eastgate search results. Return just the requested value, without punctuation at the end. If missing, reply UNKNOWN.",
                    ),
                    dict(
                        role="assistant",
                        content="",
                        tool_calls=[
                            dict(
                                type="function",
                                id="call_0",
                                function=dict(
                                    name="web_search",
                                    arguments=json.dumps({"query": query}),
                                ),
                            )
                        ],
                    ),
                    dict(
                        role="tool",
                        tool_call_id="call_0",
                        name="web_search",
                        content=text,
                    ),
                ]
                request = dict(
                    model="local",
                    messages=history,
                    tools=[tools.WEB_SEARCH_TOOL],
                    chat_template_kwargs={"enable_thinking": False},
                    seed=3407,
                    temperature=0,
                    max_tokens=-1,
                )
                reply = send("/v1/chat/completions", request)
                choice = reply["choices"][0]
                msg = choice["message"]
                output = (msg.get("content") or "").strip()
                row = dict(
                    model=args.size,
                    case=key,
                    width=width,
                    visible=notice in text,
                    chars=len(text),
                    output=output[:120],
                    asked=bool(msg.get("tool_calls")),
                    answer=answer,
                    correct=output == answer and not msg.get("tool_calls"),
                    finish=choice["finish_reason"],
                    usage=reply["usage"],
                    digest=hashlib.sha256(text.encode()).hexdigest(),
                )
                print("RESULT", row, flush=True)
                rows.append(row)
                Path(args.out).write_text(json.dumps(dict(gpu=gpu, rows=rows)))
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(20)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
            print(log.read_text(errors="replace")[-1300:])
