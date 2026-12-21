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
samples = []
options = (
    {"failed_command": True}
    if "failed_command" in inspect.signature(tools._truncate).parameters
    else {}
)
for i, pos in enumerate(["tail", "middle", "unmarked", "head"]):
    key = ("inbox", "billing", "refunds", "orders")[i]
    value = ("delivery", "finance", "returns", "warehouse")[i]
    before = (
        "ROUTES = {\n"
        + "".join(
            f'    "{k}": "{k}-v1",\n' for k in ("inbox", "billing", "refunds", "orders")
        )
        + "}\n"
    )
    expected = before.replace(f'"{key}-v1"', f'"{value}"')
    note = f"FAILED tests/test_routes.py::test_{key} - expected destination '{value}', got '{key}-v1'"
    if pos == "unmarked":
        note = f"E   AssertionError: route {key} expected '{value}', got '{key}-v1'"
    lines = [f"tests/test_client.py::test_request[{j}] PASSED" for j in range(120)]
    lines.insert({"head": 0, "tail": 120, "middle": 62, "unmarked": 57}[pos], note)
    raw = "Exit code 1:\n" + "\n".join(lines) + "\n1 failed, 120 passed\n"
    body = tools._truncate(raw, 768, **options)
    task = f"Fix the single failing route in routes.py using edit_file. Leave other entries unchanged. If the log lacks the expected value, run pytest --lf -q with terminal for a focused failure report before editing. Current routes.py:\n{before}"
    samples.append([pos, body, task, before, expected, note])
prior = work / "previews.json"
if args.state == "base":
    prior.write_text(json.dumps(samples))
    Path(args.out).write_text(
        json.dumps(
            {
                "positions": [x[0] for x in samples],
                "visible": [x[-1] in x[1] for x in samples],
            }
        )
    )
    sys.exit()
base = json.loads(prior.read_text())
assert all(x[0] == y[0] and x[2:] == y[2:] for x, y in zip(base, samples, strict=True))
width = 4096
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
for index, arm in enumerate("AAAABBAABBA"):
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

            send(
                "/v1/chat/completions",
                dict(
                    model="local",
                    messages=[dict(role="user", content="Count from one to ten.")],
                    max_tokens=16,
                    temperature=0,
                    seed=3407,
                ),
            )
            for pos, body, task, before, expected, note in (
                base if arm == "A" else samples
            ):
                start = time.perf_counter()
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
                trace = []
                result = "no-edit"
                for turn in range(2):
                    request = dict(
                        model="local",
                        messages=history,
                        tools=[tools.TERMINAL_TOOL, tools.EDIT_FILE_TOOL],
                        chat_template_kwargs={"enable_thinking": False},
                        seed=3407,
                        temperature=0,
                        max_tokens=384,
                    )
                    choice_response = send("/v1/chat/completions", request)
                    choice = choice_response["choices"][0]
                    message = choice["message"]
                    calls = message.get("tool_calls") or []
                    name_of_call = (
                        calls[0]["function"]["name"] if len(calls) == 1 else "other"
                    )
                    trace.append(
                        dict(
                            action=name_of_call,
                            finish=choice["finish_reason"],
                            usage=choice_response["usage"],
                        )
                    )
                    if len(calls) != 1:
                        break
                    try:
                        proposed = json.loads(calls[0]["function"]["arguments"])
                        trace[-1]["arguments"] = str(proposed)[:220]
                        if not isinstance(proposed, dict):
                            break
                        if name_of_call == "terminal" and not turn:
                            cmd = proposed.get("command", "").strip()
                            import shlex

                            words = shlex.split(cmd)
                            if words[:2] == ["python", "-m"]:
                                words = words[2:]
                            flags = {
                                "-q",
                                "--lf",
                                "-x",
                                "--last-failed",
                                "-v",
                                "-vv",
                                "--tb=short",
                                "--tb=line",
                                "--tb=long",
                                "--tb=no",
                                "-s",
                                "--disable-warnings",
                            }
                            if (
                                words
                                and words[0] == "pytest"
                                and flags.issuperset(words[1:])
                                and {"--lf", "--last-failed", "-q"}.intersection(
                                    words[1:]
                                )
                            ):
                                focused = "Exit code 1:\n" + note + "\n1 failed\n"
                            elif cmd in (
                                'pytest -v --tb=short 2>&1 | grep -A 20 "FAILED"',
                                'pytest -v 2>&1 | grep -A 20 "FAILED"',
                            ):
                                focused = note if "FAILED" in note else "Exit code 1:\n"
                            else:
                                result = "unsupported-command"
                                break
                            history += [
                                message,
                                dict(
                                    role="tool",
                                    name="terminal",
                                    tool_call_id=calls[0]["id"],
                                    content=focused,
                                ),
                            ]
                            continue
                        if name_of_call == "edit_file":
                            result = "invalid"
                            if proposed.get("path") in ("routes.py", "./routes.py"):
                                edits, error = tools._edit_file_parse_edits(
                                    proposed.get("edits")
                                )
                                if not error:
                                    updated, *_, error = tools._edit_file_apply_all(
                                        before, edits, "routes.py"
                                    )
                                    result = (
                                        "rejected"
                                        if error
                                        else "correct"
                                        if updated == expected
                                        else "wrong"
                                    )
                    except (TypeError, ValueError):
                        result = "invalid"
                    break
                row = dict(
                    index=index,
                    arm=arm,
                    ms=round((time.perf_counter() - start) * 1000, 2),
                    width=width,
                    pos=pos,
                    visible=note in body,
                    result=result,
                    trace=trace,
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
