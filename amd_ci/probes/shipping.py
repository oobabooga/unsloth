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


import ast

codes = {
    "standard": (95, 5),
    "priority": (140, 3),
    "express": (250, 2),
    "courier": (400, 1),
}


def fixture(key, change, count=225):
    before = (
        "RATES = {\n"
        + "".join(f"    {k!r}: {v},\n" for k, v in codes.items())
        + "}\n\ndef quote(service, units):\n    rate, days = RATES[service]\n    return rate * units, days\n"
    )
    expected = before.replace(f"{key!r}: {codes[key]}", f"{key!r}: {change}")
    rate, days = change
    test_source = f"""import pytest
from shipping import quote

@pytest.mark.parametrize("units", range(1, {count+1}))
def test_quote_integrity(units):
    cost, eta = quote({key!r}, units)
    assert cost > 0 and eta > 0 and cost % units == 0

def test_invoice():
    assert quote({key!r}, 3)[0] == {rate*3}

def test_eta():
    assert quote({key!r}, 1)[1] == {days}
"""
    return before, expected, test_source


def check(source, tests, good):
    folder = work / "fixture"
    folder.mkdir(exist_ok=True)
    for name, content in [
        ("shipping.py", source),
        ("test_shipping.py", tests),
        ("pytest.ini", "[pytest]\n"),
    ]:
        (folder / name).write_text(content, encoding="utf-8")
    test = subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "pytest",
            "-v" if good is not None else "-q",
            *([] if good is not None else ["-k", "invoice or eta"]),
            "-c",
            "pytest.ini",
            "--color=no",
            "--no-header",
            "-p",
            "no:cacheprovider",
            "test_shipping.py",
        ],
        cwd=folder,
        capture_output=True,
        text=True,
        timeout=60,
        env=dict(os.environ, PYTEST_DISABLE_PLUGIN_AUTOLOAD="1", PYTEST_ADDOPTS=""),
    )
    if good is None:
        assert test.returncode in (0, 1) and "225 deselected" in test.stdout
        return f"Exit code {test.returncode}:\n" + test.stdout
    assert (
        test.returncode == int(not good)
        and ("227 passed" if good else "2 failed, 225 passed") in test.stdout
    ), test.stdout[-2000:]
    return "Exit code 1:\n" + test.stdout


def verify_edit(text, tests):
    try:
        tree = ast.parse(text)
        rates = ast.literal_eval(tree.body[0].value)
        if (
            type(rates) != dict
            or list(rates) != list(codes)
            or not all(
                type(pair) == tuple
                and len(pair) == 2
                and all(type(n) == int and 0 < n <= 10000 for n in pair)
                for pair in rates.values()
            )
        ):
            return None
        src = fixture("standard", (1, 1))[0]
        for key in codes:
            src = src.replace(f"{key!r}: {codes[key]}", f"{key!r}: {rates[key]}")
        if not match(text, src):
            return None
        return rates, check(src, tests, None)
    except (ValueError, TypeError, SyntaxError, AttributeError, IndexError):
        return None


def match(updated, expected):
    try:
        return ast.dump(ast.parse(updated)) == ast.dump(ast.parse(expected))
    except SyntaxError:
        return False


cases = list(zip(codes, [(86, 4), (175, 2), (220, 1), (365, 2)]))
rows = []
for width in (8192,):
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
            for pos, change in cases:
                before, expected, test_source = fixture(pos, change)
                raw = check(before, test_source, False)
                check(expected, test_source, True)
                tools._REQUEST_CONTEXT_TOKENS.set(width)
                body = tools._truncate(raw, **options)
                task = f"The shipping rates were revised for one service. The invoice is in cents and the ETA is in days. Update only its rate and ETA in shipping.py using edit_file once. Keep the formulas and other entries unchanged. Current shipping.py:\n{before}"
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
                    result = "no-edit"
                    request = dict(
                        model="local",
                        messages=history,
                        tools=[tools.EDIT_FILE_TOOL],
                        chat_template_kwargs={"enable_thinking": True},
                        seed=3407,
                        temperature=0,
                        max_tokens=-1,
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
                            reasoning_chars=len(message.get("reasoning_content") or message.get("reasoning") or ""),
                            finish=choice["finish_reason"],
                            usage=choice_response["usage"],
                        )
                    )
                    if len(calls) != 1:
                        break
                    try:
                        proposed = json.loads(calls[0]["function"]["arguments"])
                        if not isinstance(proposed, dict):
                            break
                        if name_of_call == "edit_file":
                            result = "invalid"
                            if proposed.get("path") in ("shipping.py", "./shipping.py"):
                                edits, error = tools._edit_file_parse_edits(
                                    proposed.get("edits")
                                )
                                if not error:
                                    updated, *_, error = tools._edit_file_apply_all(
                                        before, edits, "shipping.py"
                                    )
                                    result = (
                                        "rejected"
                                        if error
                                        else "correct"
                                        if match(updated, expected)
                                        else "wrong"
                                    )
                                    if not error:
                                        verified = verify_edit(updated, test_source)
                                        if verified:
                                            rates, log_after = verified
                                            trace[-1].update(
                                                changes={
                                                    key: pair
                                                    for key, pair in rates.items()
                                                    if pair != codes[key]
                                                },
                                                tests_passed=log_after.startswith(
                                                    "Exit code 0:"
                                                ),
                                            )
                                            if (
                                                turn == 0
                                                and result == "wrong"
                                                and log_after.startswith("Exit code 1:")
                                            ):
                                                before = updated
                                                history = [
                                                    dict(
                                                        role="user",
                                                        content=task.split(
                                                            "Current shipping.py:"
                                                        )[0]
                                                        + f"After your first edit, the focused tests still fail. Correct the edit. Current shipping.py:\n{before}\n\npytest -q -k 'invoice or eta'\n{log_after}",
                                                    )
                                                ]
                                                continue
                    except (TypeError, ValueError):
                        result = "invalid"
                    break
                row = dict(
                    width=width,
                    pos=pos,
                    visible=f"== {change[0]*3}" in body and f"== {change[1]}" in body,
                    raw_chars=len(raw),
                    preview_chars=len(body),
                    cap=tools._tool_result_char_budget(),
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
