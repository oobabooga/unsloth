import argparse
import json
import os
import tempfile
from pathlib import Path
from unittest.mock import patch

import torch
import dense24692 as d
from unsloth_zoo import block_swap as bs, block_swap_disk as disk, integrated_device

p = argparse.ArgumentParser()
p.add_argument("--state")
p.add_argument("--checkout", type=Path)
p.add_argument("--out", type=Path)
a = p.parse_args()
assert Path(bs.__file__).resolve().is_relative_to(a.checkout.resolve())
torch.set_num_threads(1)
d.args, d.bs, d.disk, d.device = argparse.Namespace(cpu=False), bs, disk, "cuda"
os.environ.update(UNSLOTH_BLOCK_SWAP_COMPRESS="0", UNSLOTH_OFFLOAD_DISK_COMPRESS="0",
                  UNSLOTH_OFFLOAD_DISK="auto", LOCAL_WORLD_SIZE="1")
widths = [256]*12
ref = d.train(d.model(widths).cuda(), "cuda")
info = dict(hip=torch.version.hip, gpu=torch.cuda.get_device_name(), losses=ref["losses"],
            gradients=ref["gradients"], adapters=ref["adapters"])
with tempfile.TemporaryDirectory(dir=a.out.parent) as root:
    os.environ["UNSLOTH_OFFLOAD_DISK_DIR"] = root
    for mode in ["native", "discrete", "cap"]:
        with patch.object(integrated_device, "device_is_integrated_part",
                          integrated_device.device_is_integrated_part if mode=="native" else lambda i:False):
            info[mode] = d.case(widths, mode, 4, 32<<20, 8<<20 if mode=="cap" else None,
                                bs._arena_commits_up_front(), ref)
a.out.write_text(json.dumps(info,indent=2), encoding="utf-8")
