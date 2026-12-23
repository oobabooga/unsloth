#!/usr/bin/env python3
"""Probe: the Windows adapter counters behind a video decode's room, on a real shared-memory Radeon."""
import argparse, json, subprocess, sys, threading, time
from pathlib import Path

HOLD = "import torch,sys;x=torch.ones(int(sys.argv[1]),dtype=torch.uint8,device='cuda');torch.cuda.synchronize();print('held',flush=True);sys.stdin.read()"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required=True)
    ap.add_argument("--checkout", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--subdir", default="studio/backend")
    a = ap.parse_args()
    sys.path.insert(0, str(a.checkout / a.subdir))
    o = {"state": a.state}
    try:
        import torch
        from utils.hardware import hardware as hw
        from core.inference import video_vae_untiled as U
        o["tree"] = hw.__file__
        hw.detect_hardware()
        o.update(torch=torch.__version__, hip=torch.version.hip, is_rocm=hw.IS_ROCM)
        d = torch.device("cuda", 0)
        p = torch.cuda.get_device_properties(0)
        o.update(name=p.name, total=p.total_memory, unified=hw._rocm_props_are_positively_unified(p))
        decode = getattr(U, "decode_free_bytes", None)
        o["has_new"] = decode is not None
        luid = (hw._rocm_windows_hip_adapter_ids([0], [p.name]) or [(None, 0)])[0][0]
        o["luid"] = luid

        def snap(tag):
            s = {"driver": list(torch.cuda.mem_get_info(0)), "free_old": U._free_bytes(d),
                 "reserved": torch.cuda.memory_reserved(0)}
            if decode:
                s["used"] = hw._rocm_windows_adapter_memory_bytes(luid) if luid else None
                s["counted"] = hw.rocm_windows_apu_free_bytes(d)
                s["free_new"] = decode(d)
            o.setdefault("snaps", {})[tag] = s
        torch.ones(1, device=d)
        snap("idle")
        x = torch.ones(8 << 30, dtype=torch.uint8, device=d); torch.cuda.synchronize(); time.sleep(1)
        snap("own_8g")
        del x; snap("own_8g_cached"); torch.cuda.empty_cache(); time.sleep(1); snap("released")
        h = subprocess.Popen([sys.executable, "-c", HOLD, str(8 << 30)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        o["holder"] = h.stdout.readline().strip(); time.sleep(1); snap("other_8g")
        h.stdin.close(); h.wait(60); time.sleep(2); snap("other_gone")
        if decode:
            def bench(n):
                r = []
                for _ in range(n):
                    t = time.perf_counter(); v = decode(d); r.append((time.perf_counter() - t) * 1e3)
                    if v is None: o["none_reads"] = o.get("none_reads", 0) + 1
                return sorted(r)
            r = bench(200)
            o["read_ms"] = {"median": r[100], "p99": r[197], "max": r[-1]}
            res = []
            ts = [threading.Thread(target=lambda: res.append(bench(50)[-1])) for _ in range(4)]
            [t.start() for t in ts]; [t.join(120) for t in ts]
            o["threads_max_ms"] = max(res) if len(res) == 4 else None
            y = torch.randn(4096, 4096, device=d)
            for _ in range(200): y = (y @ y).clamp(-1, 1)
            b = bench(20); torch.cuda.synchronize(); o["busy_max_ms"] = b[-1]
    except BaseException as e:
        import traceback
        o["error"] = traceback.format_exc()[-1500:]
    a.out.write_text(json.dumps(o, indent=2, default=str), encoding="utf-8")
    print(json.dumps(o, indent=1, default=str), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
