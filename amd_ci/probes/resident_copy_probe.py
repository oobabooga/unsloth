#!/usr/bin/env python3
"""Probe: this checkout's _keep_groups_resident on a read-only file mapping (real ROCm torch), then pin 1 GiB
buffers until refused. Each repeat runs in a fresh child; the result JSON goes to --out."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

_MK = 'import json, sys, torch\nimport os\npath, N, D = sys.argv[1], 40, int(os.environ.get(\'PROBE_D\', 16384))\nnb = D * D * 2\nhdr = {f"w{i}": {"dtype": "BF16", "shape": [D, D], "data_offsets": [i * nb, (i + 1) * nb]} for i in range(N)}\nh = json.dumps(hdr).encode(); h += b" " * (-len(h) % 8)\ng = torch.Generator().manual_seed(1)\nwith open(path, "wb") as f:\n    f.write(len(h).to_bytes(8, "little")); f.write(h)\n    for i in range(N):\n        f.write((torch.randn(D, D, generator=g) * 0.02).to(torch.bfloat16).view(torch.uint16).numpy().tobytes())\nprint("wrote", path)\n'
_CHILD = '"""Studio _keep_groups_resident on a 20 GiB read-only file mapping, then pin 1 GiB buffers until refused."""\nimport json, mmap, os, sys, time\nimport numpy as np\nimport torch\n\ntree, path = sys.argv[1], sys.argv[2]\nsys.path.insert(0, os.path.join(tree, "studio", "backend"))\nimport core.inference.diffusion_memory as dm\nassert os.path.realpath(dm.__file__).startswith(os.path.realpath(tree)), dm.__file__\nfrom diffusers.hooks import apply_group_offloading\n\nN, D = 40, int(os.environ.get("PROBE_D", 16384))\nDEV = os.environ.get("PROBE_DEV", "cuda")\nf = open(path, "rb")\nmm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)\nhlen = int.from_bytes(mm[:8], "little")\nheader = json.loads(mm[8:8 + hlen])\n\n\nclass Net(torch.nn.Module):\n    def __init__(self):\n        super().__init__()\n        self.blocks = torch.nn.ModuleList([torch.nn.Linear(D, D, bias=False, device="meta") for _ in range(N)])\n\n    def forward(self, x):\n        for b in self.blocks:\n            x = b(x)\n            x = x / x.float().norm(dim=-1, keepdim=True).to(x.dtype) * 8\n        return x\n\n\nm = Net()\nfor i, b in enumerate(m.blocks):\n    s, e = header[f"w{i}"]["data_offsets"]\n    arr = np.frombuffer(mm, dtype=np.uint16, count=(e - s) // 2, offset=8 + hlen + s)\n    b.weight = torch.nn.Parameter(torch.from_numpy(arr).view(torch.bfloat16).view(D, D), requires_grad=False)\napply_group_offloading(m, onload_device=torch.device(DEV), offload_device=torch.device("cpu"),\n                       offload_type="block_level", num_blocks_per_group=1, use_stream=DEV == "cuda",\n                       low_cpu_mem_usage=True)\ncalls = {"clone": 0}\nif hasattr(dm, "_resident_device_copy"):\n    orig = dm._resident_device_copy\n    def counted(src, device):\n        out = orig(src, device)\n        calls["clone"] += int(out.data_ptr() != 0 and dm._resident_copy_staged() and not src.is_pinned())\n        return out\n    dm._resident_device_copy = counted\n\n\ndef avail():\n    for line in open("/proc/meminfo"):\n        if line.startswith("MemAvailable"):\n            return round(int(line.split()[1]) / 1048576, 1)\n\n\nif DEV == "cpu":\n    dm._placed_on = lambda *a, **k: False\nt0 = time.time()\nkept = dm._keep_groups_resident(m, 21 * 1024, DEV)\nif DEV == "cuda":\n    torch.cuda.synchronize()\ncopy_s = time.time() - t0\nx = torch.randn(4, D, generator=torch.Generator().manual_seed(0)).to(DEV, torch.bfloat16)\nwith torch.no_grad():\n    y = m(x).float()\nok_vals = all(torch.equal(m.blocks[i].weight.cpu(), torch.from_numpy(np.frombuffer(mm, dtype=np.uint16, count=D * D,\n              offset=8 + hlen + header[f"w{i}"]["data_offsets"][0])).view(torch.bfloat16).view(D, D)) for i in (0, 17, 39))\nres = {"tree": os.path.basename(tree.rstrip("/")), "env": os.environ.get("UNSLOTH_ROCM_RESIDENT_COPY_STAGE"),\n       "hip": torch.version.hip, "kept_mib": kept, "copy_s": round(copy_s, 1), "clones": calls["clone"],\n       "values_equal": ok_vals, "out_sum": float(y.sum()), "avail_after_copy_gib": avail()}\npins, gib = [], 1 << 30\nerr = None\nwhile len(pins) < 26:\n    try:\n        pins.append(torch.empty(gib, dtype=torch.uint8, pin_memory=True))\n    except Exception as exc:\n        err = str(exc).splitlines()[0][:160]\n        break\nres.update(pinned_gib=len(pins), pin_error=err, avail_at_end_gib=avail())\nprint("RESULT " + json.dumps(res), flush=True)\n'


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True, type = Path)
    ap.add_argument("--out", required = True, type = Path)
    ap.add_argument("--repeats", type = int, default = 2)
    ap.add_argument("--d", type = int, default = 16384)
    a = ap.parse_args()
    tmp = Path(os.environ.get("RUNNER_TEMP") or "/tmp") / "pr22790"
    tmp.mkdir(parents = True, exist_ok = True)
    ck = tmp / "ckpt.bin"
    env = dict(os.environ, PROBE_D = str(a.d), PROBE_DEV = "cuda")
    (tmp / "mk.py").write_text(_MK, encoding = "utf-8")
    (tmp / "child.py").write_text(_CHILD, encoding = "utf-8")
    obs = {"runs": [], "control_env0": []}
    if not ck.exists():
        subprocess.run([sys.executable, str(tmp / "mk.py"), str(ck)], env = env, check = True)
    def one(extra):
        p = subprocess.run([sys.executable, "-W", "ignore", str(tmp / "child.py"), str(a.checkout), str(ck)],
                           env = dict(env, **extra), capture_output = True, text = True, timeout = 1200)
        res = next((json.loads(l[7:]) for l in p.stdout.splitlines() if l.startswith("RESULT ")), None)
        return res or {"error": f"rc={p.returncode}: " + (p.stderr or p.stdout)[-600:]}
    for _ in range(a.repeats):
        obs["runs"].append(one({}))
    obs["control_env0"].append(one({"UNSLOTH_ROCM_RESIDENT_COPY_STAGE": "0"}))
    a.out.write_text(json.dumps(obs), encoding = "utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
