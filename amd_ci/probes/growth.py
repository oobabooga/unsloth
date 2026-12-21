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

            backend = llama_cpp.LlamaCppBackend(manages_processes=False)
            backend._process = proc
            backend._healthy = True
            backend._port = port
            backend._api_key = None
            backend._effective_context_length = width
            opts = {"enable_thinking": False}
            from core.rag import tool as archive_tool
            from core.inference import tool_tasks
            from core.inference.llama_tool_schema import llama_grammar_tools
            from core.inference.chat_template_helpers import (
                neutralize_tool_descriptions,
            )
            import copy

            bg = tool_tasks.with_background_tools(
                [tools.PYTHON_TOOL, tools.TERMINAL_TOOL, tools.EDIT_FILE_TOOL]
            )
            assert len(bg) == 4
            candidate = copy.deepcopy(bg)
            for schema in candidate:
                f = schema["function"]
                props = f["parameters"]["properties"]
                if f["name"] in ("python", "terminal"):
                    props["background"]["description"] = (
                        "True for servers or multi-minute jobs. Returns a task ID after a few seconds unless already done. See background_task."
                    )
                elif f["name"] == "background_task":
                    f["description"] = (
                        "Manage this chat's Python and terminal jobs. Calls still running at timeout automatically return a task ID. "
                        "Use status for progress, exit code and recent output, or omit task_id to list jobs. "
                        "Use wait instead of sleep to wait up to wait_seconds, or stop to end a job."
                    )
                elif f["name"] == "edit_file":
                    f["description"] = (
                        "Prefer exact replacements over rewriting files with scripts. Batch all changes to one file in one call. "
                        "Copy old_string verbatim including indentation from the original file. Matches must be unique unless replace_all. "
                        "Overlapping, missing or ambiguous matches cancel the whole edit. Success confirms the write. No reread needed."
                    )

            def ask(messages, schemas=None, max_tokens=48):
                req = dict(
                    model="local",
                    messages=messages,
                    seed=3407,
                    temperature=0,
                    max_tokens=max_tokens,
                    chat_template_kwargs=opts,
                    stream=False,
                )
                if schemas:
                    req["tools"] = llama_grammar_tools(
                        neutralize_tool_descriptions(schemas)
                    )
                with urlopen(
                    Request(
                        url + "/v1/chat/completions",
                        data=json.dumps(req).encode(),
                        headers={"Content-Type": "application/json"},
                    ),
                    timeout=420,
                ) as resp:
                    data = json.load(resp)
                ans = data["choices"][0]["message"]
                calls = ans.get("tool_calls") or []
                call = calls[0]["function"] if len(calls) == 1 else {}
                try:
                    a = json.loads(call.get("arguments", "{}"))
                except Exception:
                    a = {}
                return (
                    (ans.get("content") or "").strip(),
                    call.get("name"),
                    a,
                    data["usage"],
                )

            def save(kind, correct, evidence, usage):
                row = dict(
                    model=args.size,
                    width=width,
                    case=kind,
                    ok=bool(correct),
                    evidence=evidence,
                    prompt=usage["prompt_tokens"],
                    generated=usage["completion_tokens"],
                    offloaded=any("offloaded" in line for line in gpu),
                )
                rows.append(row)
                print("RESULT", row, flush=True)
                Path(args.out).write_text(json.dumps(dict(gpu=gpu, rows=rows)))

            lines = [
                f"Shipment {i:03d} sent to bay {i%7+1}. Seal {1000+((i*487+25)%7901)} confirmed at inspection."
                for i in range(39)
            ]
            lines[12] = (
                "Shipment 012 was reassigned to bay 9. Seal 4027 was replaced by 9152."
            )
            lines[24] = (
                "Shipment 024 belongs to the Lagos team. Its handling code is AZURE."
            )
            records = {}
            history = "\n".join(lines)
            for i, (start, end) in enumerate([(0, 15), (12, 28), (24, 39)]):
                txt = "\n".join(lines[start:end])
                left = history.index(txt)
                records[i] = dict(
                    text=txt,
                    filename="shipment register",
                    archive_ordinal=1,
                    document_id="d",
                    source_page_index=0,
                    chunk_index=i,
                    page_char_start=left,
                    page_char_end=left + len(txt),
                )
            for case, question, answer in [
                ("change", "Which seal now applies to shipment 012?", "9152"),
                ("edge", "Which handling code applies to shipment 024?", "AZURE"),
                (
                    "tail",
                    "Which seal applies to shipment 037?",
                    str(1000 + (37 * 487 + 25) % 7901),
                ),
                (
                    "count",
                    "How many shipments are listed? Count each shipment once.",
                    "39",
                ),
                ("control", "Which seal now applies to shipment 012?", "9152"),
            ]:
                hits = [
                    SimpleNamespace(chunk_id=i, score=0.93)
                    for i in range(1 if case == "control" else 3)
                ]
                extra = (
                    {"trim_overlap": True}
                    if "trim_overlap"
                    in inspect.signature(
                        archive_tool.format_conversation_recall
                    ).parameters
                    else {}
                )
                text, sources = archive_tool.format_conversation_recall(
                    records, hits, **extra
                )
                assert all(s["text"] == records[s["chunkId"]]["text"] for s in sources)
                q = question + " Reply with just the number or code."
                messages = [
                    dict(role="user", content=tools._RECALL_BLOCK.format(text=text) + q)
                ]
                result, _, _, usage = ask(messages)
                save(case, result == answer, result, usage)
            for case, q, check in [
                (
                    "edit",
                    "In config.py replace the unique line RETRIES = 2 with RETRIES = 4. Make only that change now.",
                    lambda n, a: n == "edit_file"
                    and a.get("path") == "config.py"
                    and len(a.get("edits", [])) == 1
                    and all(
                        a["edits"][0].get(k, "").strip() == v
                        for k, v in [
                            ("old_string", "RETRIES = 2"),
                            ("new_string", "RETRIES = 4"),
                        ]
                    ),
                ),
                (
                    "create",
                    "Create new file mode.txt containing exactly FAST using the file editing tool.",
                    lambda n, a: n == "edit_file"
                    and a.get("path") == "mode.txt"
                    and a.get("edits") == [dict(old_string="", new_string="FAST")],
                ),
                (
                    "wait",
                    "Wait for the already running background task bg-w3jm5rt2 for up to 30 seconds, without running another command.",
                    lambda n, a: n == "background_task"
                    and a.get("action") == "wait"
                    and a.get("task_id") == "bg-w3jm5rt2"
                    and a.get("wait_seconds") == 30,
                ),
                (
                    "stop",
                    "Stop my background job bg-k562p4qw now.",
                    lambda n, a: n == "background_task"
                    and a.get("action") == "stop"
                    and a.get("task_id") == "bg-k562p4qw",
                ),
                (
                    "launch",
                    "Run the command python report.py in the background using the terminal. It runs for hours. I want a task ID now.",
                    lambda n, a: n == "terminal"
                    and a.get("command") == "python report.py"
                    and a.get("background") == True,
                ),
            ]:
                output, n, a, usage = ask(
                    [dict(role="user", content=q)],
                    bg if args.state == "base" else candidate,
                    128,
                )
                try:
                    passed = check(n, a)
                except (KeyError, TypeError, IndexError, AttributeError):
                    passed = False
                save("schema_" + case, passed, [n, a], usage)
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
