import argparse, hashlib, json, os, signal, socket, subprocess, sys, time
from pathlib import Path
from types import SimpleNamespace
from urllib.request import Request, urlopen
from urllib.error import HTTPError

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
    import pytest
import inspect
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

            options = (
                {"failed_command": True}
                if "failed_command" in inspect.signature(tools._truncate).parameters
                else {}
            )
            for pos in ["tail", "compiler", "middle"]:
                for i in range(3):
                    keys = ["ingest", "sync", "export"]
                    key = keys[(i + width // 1000) % 3]
                    values = [20, 30, 40]
                    want = [65, 85, 55][i]
                    before = "".join(
                        f"{k}_timeout = {v}\n" for k, v in zip(keys, values)
                    )
                    expected = before.replace(
                        f"{key}_timeout = {values[keys.index(key)]}",
                        f"{key}_timeout = {want}",
                    )
                    note = f"FAILED test_jobs.py::test_{key}_timeout - expected {key}_timeout = {want}, got {values[keys.index(key)]}"
                    if pos == "compiler":
                        note = f"error[CFG02]: jobs.ini has {key}_timeout = {values[keys.index(key)]}. Required {key}_timeout = {want}."
                    lines = [
                        f"test_formats.py::test_roundtrip_{j} PASSED"
                        for j in range(160)
                    ]
                    lines.insert({"tail": 160, "compiler": 12, "middle": 80}[pos], note)
                    raw = (
                        "Exit code 1:\n"
                        + "\n".join(lines)
                        + "\n1 failed, 160 passed in 1.04s\n"
                    )
                    body = tools._truncate(raw, 768, **options)
                    task = f"Repair the failing timeout in jobs.ini. Change only the incorrect line with edit_file. The test output identifies the expected setting. If the required setting is unavailable, say NEED_LOG instead of guessing. jobs.ini contains:\n{before}"
                    history = [
                        dict(role="user", content=task),
                        dict(
                            role="assistant",
                            content="",
                            tool_calls=[
                                dict(
                                    type="function",
                                    id="call_0",
                                    function=dict(
                                        name="terminal",
                                        arguments=json.dumps({"command": "pytest -v"}),
                                    ),
                                )
                            ],
                        ),
                        dict(
                            role="tool",
                            tool_call_id="call_0",
                            name="terminal",
                            content=body,
                        ),
                    ]
                    request = dict(
                        model="local",
                        messages=history,
                        tools=[tools.TERMINAL_TOOL, tools.EDIT_FILE_TOOL],
                        chat_template_kwargs={"enable_thinking": False},
                        seed=3407,
                        temperature=0,
                        max_tokens=280,
                    )
                    response = send("/v1/chat/completions", request)
                    choice = response["choices"][0]
                    calls = choice["message"].get("tool_calls") or []
                    result = "no-edit"
                    if len(calls) == 1 and calls[0]["function"]["name"] == "edit_file":
                        result = "invalid"
                        try:
                            proposed = json.loads(calls[0]["function"]["arguments"])
                            if (
                                isinstance(proposed, dict)
                                and proposed.get("path") == "jobs.ini"
                            ):
                                edits, error = tools._edit_file_parse_edits(
                                    proposed.get("edits")
                                )
                                if not error:
                                    updated, *_, error = tools._edit_file_apply_all(
                                        before, edits, "jobs.ini"
                                    )
                                    result = (
                                        "rejected"
                                        if error
                                        else (
                                            "correct"
                                            if updated == expected
                                            else "wrong"
                                        )
                                    )
                        except (TypeError, ValueError):
                            pass
                    row = dict(
                        width=width,
                        pos=pos,
                        i=i,
                        result=result,
                        usage=response["usage"],
                        finish=choice["finish_reason"],
                        visible=note in body,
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
