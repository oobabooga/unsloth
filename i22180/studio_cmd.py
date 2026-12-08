#!/usr/bin/env python3
"""Build the llama-server argv + env that Studio's own backend (a given checkout) would launch, without launching it.

Real LlamaCppBackend.load_model on the real binary + GGUF + host probes; only the final llama-server spawn is
intercepted (captured, a fake process returned) and the health wait short-circuited. Writes JSON {cmd, env_delta}.
"""
import argparse
import json
import os
import subprocess
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", required=True, help="studio/backend dir of the Studio checkout")
    ap.add_argument("--server", required=True, help="llama-server(.exe) path")
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache-type-kv", default="q8_0")
    ap.add_argument("--extra", default="-c 1048576 --parallel 2 --spec-type draft-mtp --ctx-checkpoints 1")
    ap.add_argument("--n-ctx", type=int, default=1048576)
    ap.add_argument("--n-parallel", type=int, default=2)
    ns = ap.parse_args()
    sys.path.insert(0, os.path.abspath(ns.backend))
    from core.inference.llama_cpp import GgufLoadIntent, LlamaCppBackend

    server = os.path.abspath(ns.server)
    real_popen = subprocess.Popen
    captured = {}

    def is_launch(cmd):
        try:
            return os.path.normcase(os.path.abspath(str(cmd[0]))) == os.path.normcase(server) and "--port" in [str(c) for c in cmd]
        except Exception:  # noqa: BLE001
            return False

    class FakeProc:
        pid = 2 ** 31 - 1
        stdout = ()
        stderr = ()
        returncode = None

        def poll(self):
            return None

        def terminate(self):
            pass

        def kill(self):
            pass

        def wait(self, timeout=None):
            return 0

    class PatchedPopen(real_popen):
        def __new__(cls, cmd, *a, **k):
            if is_launch(cmd):
                captured["cmd"] = [str(c) for c in cmd]
                env = k.get("env") or dict(os.environ)
                captured["env_delta"] = {kk: vv for kk, vv in env.items() if os.environ.get(kk) != vv}
                return FakeProc()
            return real_popen(cmd, *a, **k)

    subprocess.Popen = PatchedPopen
    b = LlamaCppBackend()
    b._find_llama_server_binary = lambda include_denied=False: server
    b._wait_for_health = lambda *a, **k: True
    b._record_server_pid = lambda *a, **k: None
    b._clear_server_pid = lambda *a, **k: None
    intent = GgufLoadIntent(
        gguf_path=os.path.abspath(ns.model),
        model_identifier="unsloth/Qwen4-35B-A3B-GGUF",
        n_ctx=ns.n_ctx,
        n_parallel=ns.n_parallel,
        cache_type_kv=ns.cache_type_kv,
        extra_args=tuple(ns.extra.split()),
    )
    err = None
    try:
        ok = b.load_model(intent)
    except Exception as ex:  # noqa: BLE001
        ok = False
        err = repr(ex)[:2000]
    finally:
        subprocess.Popen = real_popen
    res = {"ok": bool(ok), "error": err, "cmd": captured.get("cmd"), "env_delta": captured.get("env_delta"),
           "warning": getattr(b, "last_load_warning", None)}
    with open(ns.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    print(json.dumps({"ok": res["ok"], "error": err, "cmd": res["cmd"]})[:4000], flush=True)
    os._exit(0 if res["cmd"] else 2)


if __name__ == "__main__":
    main()
