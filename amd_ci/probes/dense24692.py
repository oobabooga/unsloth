"""Run once per checkout. CPU mode tests placement and restores spills before training."""
import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys
import tempfile
from types import ModuleType
from unittest.mock import patch

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint


class Dense(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.up = nn.Linear(512, hidden, bias=False).requires_grad_(False)
        self.down = nn.Linear(hidden, 512, bias=False).requires_grad_(False)
        self.lora_A = nn.Linear(512, 8, bias=False)
        self.lora_B = nn.Linear(8, hidden, bias=False)

    def forward(self, x):
        return x + self.down(torch.tanh(self.up(x) + self.lora_B(self.lora_A(x))))


def model(widths):
    torch.manual_seed(3407)
    return nn.ModuleList(Dense(width) for width in widths)


def digest(tensors):
    h = hashlib.sha256()
    for t in tensors:
        h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def train(layers, device):
    params = [p for p in layers.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=0.125)
    initial = digest(params)
    g = torch.Generator(device=device).manual_seed(731)
    losses, gradients = [], []
    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        x = torch.randn(2, 16, 512, device=device, generator=g, requires_grad=True)
        for layer in layers:
            x = checkpoint(layer, x, use_reentrant=False)
        loss = x.square().mean()
        loss.backward()
        losses.append(loss.item())
        gradients.append(digest(p.grad for p in params))
        opt.step()
    with torch.no_grad():
        x = torch.randn(2, 16, 512, device=device, generator=g)
        for layer in layers:
            x = layer(x)
    final = digest(params)
    assert final != initial and torch.isfinite(x).all() and torch.isfinite(torch.tensor(losses)).all()
    return dict(losses=losses, gradients=gradients, adapters=final, output=digest([x]))


def spill(layer):
    assert bs._spill_layer_weights(layer, set(), lambda n: n) > 0


def cpu_plan(layers):
    # Stop after the real host fit and before hooks or CUDA allocation.
    class Planned(BaseException):
        pass

    sw = bs.BlockSwap.__new__(bs.BlockSwap)
    with patch.object(torch.cuda, "Stream"), patch.object(torch.cuda, "Event"), \
         patch.object(bs, "_can_register", return_value=True), \
         patch.object(bs, "_patch_peft_adapter_save", side_effect=Planned):
        try:
            sw.__init__(layers, len(layers), 1, device="cpu", model=layers)
        except Planned:
            return sw
        else:
            raise AssertionError("missed placement boundary")


def case(widths, name, existing, room, cap, upfront, reference):
    layers = model(widths)
    initial = set(range(len(layers) - existing, len(layers)))
    for i in sorted(initial):
        spill(layers[i])
    os.environ["UNSLOTH_OFFLOAD_HOST_LIMIT"] = str(cap) if cap else ""
    total = 96 << 30
    with patch.object(bs, "_host_memory", return_value=(total, bs._host_reserve(total) + room)), \
         patch.object(bs, "_arena_commits_up_front", return_value=upfront):
        sw = cpu_plan(layers) if args.cpu else bs.BlockSwap(layers, len(layers), 1, model=layers)
    try:
        indices = (sorted(initial | sw._to_spill) if args.cpu else
                   [i for i,b in enumerate(sw.blocks) if b.disk is not None])
        sizes = [b.nbytes() for b in sw.blocks]
        disk_bytes = sum(sizes[i] for i in indices)
        ring = sw._staging_bytes()
        row = dict(case=name, upfront=upfront, initial=existing, room=room, cap=cap,
                   disk_indices=indices, disk_bytes=disk_bytes, staging=ring,
                   per_block=sw._per_block_pack, credit=sum(sw._host_credit))
        assert not cap or sum(sizes) - disk_bytes + ring <= cap
        if name == "cap":
            assert len(indices) > 0
        if name in ("normal", "tight"):
            assert len(indices) == 0
        if args.cpu:
            for i in indices:
                if i not in initial:
                    spill(layers[i])
                for _, p in bs._swappable(layers[i]):
                    ref = disk.disk_ref(p)
                    buf, owner = disk.read_bytes(ref.store, ref.offset, ref.nbytes)
                    p.data = buf.view(ref.dtype).view(ref.shape).clone()
                    del p._unsloth_disk
        result = train(layers, device)
        assert result == reference, (row, result, reference)
        if not args.cpu:
            stats = sw._disk_stats(False)
            assert stats["disk_bytes"] == disk_bytes
            assert stats["disk_read_bytes"] >= disk_bytes
            row.update(reads=stats["disk_reads"], read_bytes=stats["disk_read_bytes"],
                       pinned=sw.pinned_bytes)
        print("PARITY", json.dumps(row), flush=True)
        return row
    finally:
        if not args.cpu:
            sw.remove()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--zoo", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    device = "cpu" if args.cpu else "cuda"
    torch.set_num_threads(1)
    os.environ.update(UNSLOTH_BLOCK_SWAP_COMPRESS="0", UNSLOTH_OFFLOAD_DISK_COMPRESS="0",
                      UNSLOTH_OFFLOAD_DISK="auto", LOCAL_WORLD_SIZE="1")
    source = args.zoo.resolve() / "unsloth_zoo"
    package = sys.modules["unsloth_zoo"] = ModuleType("unsloth_zoo")
    package.__path__ = [str(source)]
    bs = importlib.import_module("unsloth_zoo.block_swap")
    disk = importlib.import_module("unsloth_zoo.block_swap_disk")
    assert bs._disk() is disk and all(Path(m.__file__).parent == source for m in (bs, disk))
    if not args.cpu:
        assert torch.cuda.is_available(), "GPU required"
    report = dict(source=str(source), torch=torch.__version__, device=device,
                  sha256={m.__name__: hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest()
                          for m in (bs, disk)}, layouts={})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    M = 1 << 20
    with tempfile.TemporaryDirectory(dir=args.out.resolve().parent) as scratch:
        os.environ["UNSLOTH_OFFLOAD_DISK_DIR"] = scratch
        for layout, widths in (("equal", [256] * 16), ("alternating", [128, 384] * 8)):
            reference = train(model(widths).to(device), device)
            rows = []
            report["layouts"][layout] = dict(reference=reference, cases=rows)
            for upfront in dict.fromkeys([bs._arena_commits_up_front(), True]):
                for name, existing, room, cap in (
                    ("normal", 0, 32*M, None), ("existing", 4, 32*M, None),
                    ("tight", 0, 4*M, None), ("pressure", 0, M, None),
                    ("both", 4, M, None), ("cap", 0, 32*M, 8*M),
                ):
                    rows.append(case(widths, name, existing, room, cap, upfront, reference))
                    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("PASS", device, args.out)
