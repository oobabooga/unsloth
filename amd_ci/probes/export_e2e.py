"""Cancel real exports of a small real model mid save, base vs head, then finish the same exports."""
import json, os, subprocess, sys, tempfile, threading, time
from pathlib import Path


def side(name, home):
    os.chdir(os.environ["ARM_BACKEND"]); sys.path.insert(0, os.environ["ARM_BACKEND"])
    from core.export import get_export_backend
    from utils.paths.storage_roots import resolve_export_dir
    import core.export.reap as reap
    root = Path(resolve_export_dir()); tmp = Path(tempfile.gettempdir())
    out = {"arm": name, "reap": reap.__file__}
    orch = get_export_backend()

    def files():
        return {str(p): p.stat().st_size for r in (root, tmp) if r.exists() for p in r.rglob("*") if p.is_file()}

    def load():
        ok = orch.load_checkpoint("unsloth/Qwen3-0.6B", max_seq_length = 512, load_in_4bit = False)
        assert ok[0], ok

    def export(kind, folder):
        if kind == "gguf":
            return orch.export_gguf(folder, "q4_k_m")
        return orch.export_merged_model(folder, compressed_method = "torchao_fp8")

    for kind in ("gguf", "torchao"):
        load()
        before, res = files(), []
        t = threading.Thread(target = lambda: res.append(export(kind, f"cancel-{kind}")), daemon = True)
        t.start()
        big = 0
        while t.is_alive() and big < 300e6:
            time.sleep(0.05)
            try:
                big = max([v for k, v in files().items() if k not in before] or [0])
            except OSError:
                pass
        t0 = time.time(); stopped = orch.cancel_export(); took = time.time() - t0
        left = {k: v for k, v in files().items() if k not in before and v > 1e6}
        t.join(60)
        out[f"cancel_{kind}"] = {"stopped": stopped, "seconds": round(took, 2), "big_when_cancelled_mb": big // 1e6,
                                 "left_mb": round(sum(left.values()) / 1e6), "left": list(left)[:5], "result": str(res)[:200]}
        print(name, json.dumps(out[f"cancel_{kind}"]), flush = True)
        Path(home, "out.json").write_text(json.dumps(out, indent = 1), encoding = "utf-8")
    for kind in ("gguf", "torchao"):
        load()
        before = files()
        r = export(kind, f"full-{kind}")
        new = {k: v for k, v in files().items() if k not in before}
        out[f"full_{kind}"] = {"result": str(r)[:300], "files": {k: v for k, v in new.items() if v > 1e4 or "owner" in k},
                               "markers": [k for k in new if k.endswith(".unsloth_reap_owner")]}
        print(name, json.dumps(out[f"full_{kind}"]), flush = True)
        Path(home, "out.json").write_text(json.dumps(out, indent = 1), encoding = "utf-8")
    orch._shutdown_subprocess()
    out["markers_at_end"] = [k for k in files() if k.endswith(".unsloth_reap_owner")]
    Path(home, "out.json").write_text(json.dumps(out, indent = 1))


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--side":
        side(sys.argv[2], sys.argv[3]); sys.exit()
    print({k: v for k, v in os.environ.items() if k.startswith("STUDIO_") and "TOKEN" not in k}, flush = True)
    here, res = Path.cwd(), {}
    for arm in ("BASE", "HEAD"):
        home = here / f"home_{arm}"; (home / "tmp").mkdir(parents = True)
        env = dict(os.environ, ARM_BACKEND = os.environ[f"STUDIO_{arm}_BACKEND"], UNSLOTH_STUDIO_HOME = str(home / "studio"), TMPDIR = str(home / "tmp"))
        rc = subprocess.run([os.environ[f"STUDIO_{arm}_PYTHON"], "-u", os.path.abspath(__file__), "--side", arm, str(home)], env = env).returncode
        f = home / "out.json"
        res[arm] = json.loads(f.read_text()) if f.exists() else {"rc": rc}
    Path("result.json").write_text(json.dumps(res, indent = 1)); print("RESULT", json.dumps(res), flush = True)
    sys.exit(0 if all("markers_at_end" in v for v in res.values()) else 1)
