#!/usr/bin/env python3
"""NPU probe: does this checkout's Studio NPU backend install its pinned FastFlowLM and serve a chat
on the host's XDNA 2 NPU?

Observes only (criteria/npu_flm_regression.py judges). Per state, in a fresh Studio NPU root:
  host      kernel, amdxdna module, /dev/accel nodes, memlock limit, CPU
  detect    utils.hardware.npu.detect_amd_npu()
  enable    LemonadeNpuBackend.enable(): install the pinned FastFlowLM, `flm validate`
  catalog   model count, labels Studio must hide, context caps of the tags we cap
  chat      download + load MODEL, a greedy chat, a tool-call history round trip, unload
Head (or --extras) also runs:
  upgrade   enable() over the base state's root (old pin installed, model downloaded): the new
            pin is installed and the downloaded model is kept
  lemonade  the same enable + chat with UNSLOTH_NPU_LEMONADE=1 (lemond serves FastFlowLM)

  python npu_flm_probe.py --state base --checkout states/base --out obs.json
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
import urllib.request
from pathlib import Path

MODEL = "qwen3:0.6b"
CAPPED = ("lfm3:1.7b", "lfm3-dspark:1.7b", "qwen3.8-mtp:27b", "qwen3.8-dflash2:27b", "qwen3:0.6b")
HIDDEN_LABELS = {"embeddings", "transcription", "single-turn", "decision"}


def _err(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"[:800]


def _run(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output = True, text = True, timeout = 60).stdout.strip()[:2000]
    except Exception as exc:  # noqa: BLE001
        return f"ERR {_err(exc)}"


def host_facts() -> dict:
    facts = {"platform": platform.platform(), "machine": platform.machine(), "python": sys.version.split()[0]}
    if sys.platform.startswith("linux"):
        facts["kernel"] = platform.release()
        facts["amdxdna_loaded"] = Path("/sys/module/amdxdna").exists()
        facts["accel_nodes"] = sorted(str(p) for p in Path("/dev/accel").glob("accel*")) if Path("/dev/accel").exists() else []
        facts["memlock"] = _run(["bash", "-c", "ulimit -l"])
        facts["groups"] = _run(["id"])
        facts["cpu"] = _run(["bash", "-c", "grep -m1 'model name' /proc/cpuinfo"])
    else:
        facts["cpu"] = platform.processor()
    return facts


def chat(upstream, messages: list, **extra) -> dict:
    body = {"model": upstream.model, "messages": messages, "max_tokens": 48, "temperature": 0, "stream": False, **extra}
    req = urllib.request.Request(
        f"{upstream.base_url}/chat/completions",
        data = json.dumps(body).encode(),
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {upstream.api_key}"},
    )
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout = 600) as r:
            out = json.load(r)
        msg = (out.get("choices") or [{}])[0].get("message") or {}
        return {"status": 200, "content": (msg.get("content") or "")[:400],
                "reasoning_len": len(msg.get("reasoning_content") or ""),
                "usage": out.get("usage"), "s": round(time.time() - t0, 2)}
    except urllib.error.HTTPError as exc:
        return {"status": exc.code, "error": exc.read().decode(errors = "replace")[:600]}
    except Exception as exc:  # noqa: BLE001
        return {"status": None, "error": _err(exc)}


def flm_version(backend) -> object:
    try:
        return backend._flm_version()
    except Exception as exc:  # noqa: BLE001
        return f"ERR {_err(exc)}"


def run_flow(npu_mod, root: Path, *, do_chat: bool = True) -> dict:
    """enable, catalog, and (do_chat) download + load + chat + unload, all through Studio's backend."""
    obs: dict = {"root": str(root)}
    backend = npu_mod.LemonadeNpuBackend(root = root)
    try:
        t0 = time.time()
        try:
            status = backend.enable()
            obs["enable"] = {"ok": True, "s": round(time.time() - t0, 1), "state": status.get("state"),
                             "versions": status.get("versions")}
        except Exception as exc:  # noqa: BLE001
            obs["enable"] = {"ok": False, "s": round(time.time() - t0, 1), "error": _err(exc),
                             "status": _safe(backend.status)}
            return obs
        obs["validation"] = {k: v for k, v in (backend._validation or {}).items() if k != "report"}
        obs["validation_report"] = str((backend._validation or {}).get("report"))[:1500]
        obs["flm_version"] = flm_version(backend)
        try:
            models = backend.catalog()
            obs["catalog"] = {
                "count": len(models),
                "hidden_label_leaks": sorted(m.id for m in models if HIDDEN_LABELS & set(m.labels)),
                "gpu_leaks": sorted(m.id for m in models if "-oga-hipep" in m.checkpoint),
                "context": {m.checkpoint: m.max_context_length for m in models if m.checkpoint in CAPPED},
                "ids_sample": sorted(m.id for m in models)[:80],
            }
            target = next((m for m in models if m.checkpoint == MODEL), None)
        except Exception as exc:  # noqa: BLE001
            obs["catalog"] = {"error": _err(exc)}
            return obs
        if not do_chat:
            obs["model_downloaded_before"] = bool(target and target.downloaded)
            return obs
        if target is None:
            obs["chat"] = {"error": f"{MODEL} not in catalog"}
            return obs
        obs["model_downloaded_before"] = target.downloaded
        t0 = time.time()
        try:
            last = None
            for event in backend.download(target.id):
                last = event
            obs["download"] = {"ok": True, "s": round(time.time() - t0, 1), "last": str(last)[:300]}
        except Exception as exc:  # noqa: BLE001
            obs["download"] = {"ok": False, "error": _err(exc)}
            return obs
        t0 = time.time()
        try:
            loaded = backend.load(target.id, context_length = 4096)
            obs["load"] = {"ok": True, "s": round(time.time() - t0, 1), "id": loaded.id,
                           "context": backend.loaded_context_length}
        except Exception as exc:  # noqa: BLE001
            obs["load"] = {"ok": False, "s": round(time.time() - t0, 1), "error": _err(exc)}
            return obs
        up = backend.upstream()
        obs["chat"] = chat(up, [{"role": "user", "content": "What is 2+3? Answer with just the number. /no_think"}])
        tools = [{"type": "function", "function": {"name": "add", "description": "Add two integers",
                  "parameters": {"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
                                 "required": ["a", "b"]}}}]
        obs["tool_history"] = chat(up, [
            {"role": "user", "content": "Add 2 and 3 with the tool. /no_think"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "call_1", "type": "function", "function": {"name": "add", "arguments": "{\"a\": 2, \"b\": 3}"}}]},
            {"role": "tool", "tool_call_id": "call_1", "content": "5"},
        ], tools = tools)
        try:
            obs["unload"] = {"ok": True, "id": backend.unload()}
        except Exception as exc:  # noqa: BLE001
            obs["unload"] = {"ok": False, "error": _err(exc)}
        return obs
    finally:
        try:
            backend.shutdown()
        except Exception as exc:  # noqa: BLE001
            obs["shutdown_error"] = _err(exc)


def _safe(fn):
    try:
        return fn()
    except Exception as exc:  # noqa: BLE001
        return f"ERR {_err(exc)}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True, type = Path)
    ap.add_argument("--out", required = True, type = Path)
    ap.add_argument("--extras", choices = ("auto", "on", "off"), default = "auto")
    args = ap.parse_args()
    checkout = args.checkout.resolve()
    scratch = Path(os.environ.get("RUNNER_TEMP") or tempfile.gettempdir()) / "npu_flm_probe"
    scratch.mkdir(parents = True, exist_ok = True)
    os.environ["UNSLOTH_STUDIO_HOME"] = str(scratch / f"home_{args.state}")
    os.environ.pop("UNSLOTH_NPU_LEMONADE", None)
    sys.path.insert(0, str(checkout / "studio" / "backend"))
    sys.path.insert(0, str(checkout / "studio"))
    obs: dict = {"state": args.state, "checkout": str(checkout), "host": host_facts()}
    try:
        pins = json.loads((checkout / "studio" / "lemonade_prebuilt_pins.json").read_text(encoding = "utf-8"))
        obs["pinned_flm"] = pins["fastflowlm"]["version"]
        obs["pinned_lemonade"] = pins["lemonade"]["version"]
        from utils.hardware.npu import detect_amd_npu
        obs["detect"] = detect_amd_npu()
        from core.inference import npu_backend as npu_mod
        obs["npu_backend_file"] = npu_mod.__file__
        obs["installer_file"] = npu_mod._installer_module().__file__
        if not obs["detect"].get("supported"):
            obs["_skipped"] = ["enable", "chat", "upgrade", "lemonade"]
        else:
            root = scratch / f"root_{args.state}"
            shutil.rmtree(root, ignore_errors = True)
            obs["direct"] = run_flow(npu_mod, root)
            extras = args.extras == "on" or (args.extras == "auto" and args.state == "head")
            if extras:
                base_root = scratch / "root_base"
                if (base_root / "flm").exists():
                    up = run_flow(npu_mod, base_root, do_chat = False)
                    up["model_folder_kept"] = any((base_root / "flm").rglob("config.json"))
                    obs["upgrade"] = up
                else:
                    obs["upgrade"] = {"skipped": "no base root (base did not run first or failed early)"}
                os.environ["UNSLOTH_NPU_LEMONADE"] = "1"
                try:
                    lroot = scratch / f"root_{args.state}_lemonade"
                    shutil.rmtree(lroot, ignore_errors = True)
                    obs["lemonade"] = run_flow(npu_mod, lroot)
                finally:
                    os.environ.pop("UNSLOTH_NPU_LEMONADE", None)
    except Exception as exc:  # noqa: BLE001
        obs["probe_error"] = _err(exc)
        obs["traceback"] = traceback.format_exc()[-3000:]
    args.out.parent.mkdir(parents = True, exist_ok = True)
    args.out.write_text(json.dumps(obs, indent = 2, default = str), encoding = "utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
