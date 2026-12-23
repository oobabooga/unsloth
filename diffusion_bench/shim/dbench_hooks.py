# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Benchmark-only hooks installed into a stack's process (BlineUI server, Studio server, in-process Studio) by
shim/sitecustomize.py (PYTHONPATH) or directly by run_cell.py. Every hook is inert unless its env var is set, and
none changes what the app computes:

  DBENCH_SIM_TOTAL_MIB=<n>  torch.cuda.mem_get_info reports min(total, n MiB) so a planner that sizes headroom from
                            the card's total decides like a smaller card; free stays the real (ballast-reduced) figure.
                            Labelled "simulated" in the record (the tester's simtotal/sitecustomize.py).
  DBENCH_PNG_COMPRESS_LEVEL=<0-9>  the baseline UI's SaveImage writes PNGs at this zlib level (its own is a fixed 4),
                            the level every stack is pinned to (engines.png_pin_level)
  DBENCH_PARITY_DUMP=<path> JSON lines for the parity gate (parity.py), one per event, wall-clock stamped:
      {"ev": "sigmas", "stack", "sigmas": [...], "cfg"}         BlineUI CFGGuider.sample / diffusers set_timesteps
      {"ev": "call", "stack", "items": batch, "cls"}            one denoiser evaluation (BlineUI BaseModel.apply_model,
                                                                a diffusers transformer / UNet forward)
      {"ev": "noise", "stack", "device", "dtype", "shape", "sha"} the initial noise (BlineUI at the guider, diffusers
                                                                randn_tensor), sha over its fp32 values
  DBENCH_SHARED_NOISE=<dir> + DBENCH_SHARED_NOISE_REQ=<request json>  shared initial noise (quality cells): run_cell
                            writes {family, seed, width, height, frames, nonce} to the request file before each render;
                            the canonical tensor is the baseline UI's own (noise_layouts.canonical_noise: CPU generator
                            seeded with the request seed, fp32 randn over its latent shape). The baseline UI's guider
                            checks its own draw against it (replaced if it differs) and stores it in <dir>; every other
                            stack's draw of the stack layout's shape (diffusers / SGLang / vLLM-Omni randn_tensor) is
                            replaced by that tensor in its layout (noise_layouts.LAYOUTS). Each decision is an event:
      {"ev": "shared_noise", "stack", "action": injected | verified_own | replaced | shape_mismatch | unavailable,
       "family", "seed", "draw", "canonical_sha", "canonical_shape", "layout", "stack_shape", "roundtrip_sha",
       "delivered_sha", "cast_ok", "source": file | regenerated}
                            canonical_sha is over the canonical fp32 tensor; delivered_sha over what the stack got,
                            converted back to the canonical layout; cast_ok: that equals the canonical tensor rounded
                            to the stack's dtype (bf16 latents), so equal canonical_sha on two stacks proves one tensor
  DBENCH_STACK=<stack>      the stack name these events carry (run_cell sets it from arm.stack)

Patches are applied right after the target module executes (a meta-path finder), so an app's own import order
(BlineUI configures the allocator before importing torch) is never changed.
"""

from __future__ import annotations

import functools
import hashlib
import importlib.abc
import importlib.util
import json
import os
import sys
import threading
import time

_PATCHES: dict = {}
_LOCK = threading.Lock()
_EXT = None


def _ext(name: str) -> str:
    """extnames.ext, loaded by file path: the toolkit root is never put on a server's sys.path (its ``models`` /
    ``common`` would shadow the server's own)."""
    global _EXT
    if _EXT is None:
        try:
            spec = importlib.util.spec_from_file_location("dbench_extnames",
                                                          os.path.join(os.path.dirname(os.path.dirname(
                                                              os.path.abspath(__file__))), "extnames.py"))
            mod = importlib.util.module_from_spec(spec)
            # registered before it runs: torch.compile traces into the hooks and imports the module of every
            # function it meets; unregistered, Dynamo raised "No module named 'dbench_extnames'" and the Studio
            # parity probe (FLUX.3, Krea, LTX-2.5, SDXL) ran eager instead of compiled
            sys.modules.setdefault("dbench_extnames", mod)
            spec.loader.exec_module(mod)
            _EXT = mod.ext
        except Exception:  # noqa: BLE001 - no extnames beside the shim: the names are already real
            _EXT = lambda s: s  # noqa: E731
    return _EXT(name)
_DONE = "_dbench_hooks_installed"


def _compiling() -> bool:
    """True while Dynamo traces (torch.compiler.is_compiling, which Dynamo folds to a constant): a hook body then
    does nothing, so a hook inside a compiled region adds no graph break and no recompile (time.time() and file
    writes are untraceable). The compiled code then never calls it, so that region's events go missing and the
    parity gate fails closed on missing evidence instead of timing a broken graph."""
    torch = sys.modules.get("torch")
    if torch is None:
        return False
    try:
        return bool(torch.compiler.is_compiling())
    except Exception:  # noqa: BLE001 - older torch
        try:
            return bool(torch._dynamo.is_compiling())
        except Exception:  # noqa: BLE001
            return False


def _emit(event: dict) -> None:
    path = os.environ.get("DBENCH_PARITY_DUMP")
    if not path or _compiling():
        return
    event = {"t": time.time(), "pid": os.getpid(), **event}
    try:
        line = json.dumps(event, default = str, allow_nan = False)
    except ValueError:
        line = json.dumps({**{k: v for k, v in event.items() if k in ("t", "pid", "ev", "stack")},
                           "error": "non-finite values in event"})
    with _LOCK, open(path, "a", encoding = "utf-8") as f:
        f.write(line + "\n")


def _floats(x) -> list:
    try:
        return [float(v) for v in x.detach().float().cpu().flatten().tolist()]
    except Exception:  # noqa: BLE001
        try:
            return [float(v) for v in x]
        except Exception:  # noqa: BLE001
            return []


def _noise_event(stack: str, t) -> dict:
    try:
        arr = t.detach().to("cpu", dtype = __import__("torch").float32).contiguous().numpy()
        sha = hashlib.sha256(arr.tobytes()).hexdigest()[:16]
    except Exception:  # noqa: BLE001
        sha = None
    return {"ev": "noise", "stack": stack, "device": str(getattr(t, "device", None)),
            "dtype": str(getattr(t, "dtype", None)).replace("torch.", ""), "shape": list(getattr(t, "shape", [])),
            "sha": sha}


# ---------------------------------------------------------------------------------------------- shared noise
_NL = None
_SHARED: dict = {}      # (family, stack, seed, w, h, frames) -> prepared injection (one entry: renders are serial)
_DRAWS: dict = {}       # request nonce -> draws seen (stage index of a two-stage pipeline)


def _layouts():
    """noise_layouts, loaded by file path beside the shim's parent (never on a server's sys.path)."""
    global _NL
    if _NL is None:
        path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "noise_layouts.py")
        spec = importlib.util.spec_from_file_location("dbench_noise_layouts", path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules.setdefault("dbench_noise_layouts", mod)  # Dynamo imports the module of every function it meets
        spec.loader.exec_module(mod)
        _NL = mod
    return _NL


def _stack(default: str) -> str:
    return os.environ.get("DBENCH_STACK") or default


def _noise_request() -> "dict | None":
    """The current render's shared-noise request (run_cell writes it before each render, removes it after), None
    when shared noise is off or no render is in flight."""
    path = os.environ.get("DBENCH_SHARED_NOISE_REQ")
    if not path or not os.environ.get("DBENCH_SHARED_NOISE"):
        return None
    try:
        with open(path, encoding = "utf-8") as f:
            req = json.load(f)
    except Exception:  # noqa: BLE001
        return None
    if not isinstance(req, dict) or req.get("seed") is None or not req.get("family"):
        return None
    return req


def _draw_index(req: dict) -> int:
    key = str(req.get("nonce"))
    with _LOCK:
        n = _DRAWS.get(key, 0)
        _DRAWS.clear() if len(_DRAWS) > 64 else None
        _DRAWS[key] = n + 1
    return n


def _shared(req: dict, stack: str) -> dict:
    """The prepared injection for this request on this stack (noise_layouts.prepare), the canonical tensor read from
    the store when the baseline UI already wrote it (source "file"), else regenerated (identical by construction;
    canonical_sha is the proof either way)."""
    key = (req.get("family"), stack, int(req["seed"]), int(req.get("width") or 0), int(req.get("height") or 0),
           req.get("frames"))
    if key in _SHARED:
        return _SHARED[key]
    nl = _layouts()
    info = nl.prepare(req["family"], stack, int(req["seed"]), int(req.get("width") or 0),
                      int(req.get("height") or 0), req.get("frames"))
    info["source"] = "regenerated"
    store = os.environ.get("DBENCH_SHARED_NOISE")
    if "error" not in info and store:
        path = os.path.join(store, nl.store_name(req["family"], int(req["seed"]), info["canonical_shape"]))
        try:
            if os.path.isfile(path):
                import numpy as np
                import torch

                can = torch.from_numpy(np.load(path)).float()
                if list(can.shape) == list(info["canonical_shape"]):
                    info.update({"canonical": can, "canonical_sha": nl.sha16(can), "source": "file",
                                 "stack_tensor": nl.to_stack(info["layout"], can)})
                    info["roundtrip_sha"] = nl.sha16(nl.from_stack(info["layout"], info["stack_tensor"],
                                                                   info["canonical_shape"]))
        except Exception:  # noqa: BLE001 - an unreadable store file: the regenerated tensor stands
            pass
    _SHARED.clear()
    _SHARED[key] = info
    return info


def _store_canonical(req: dict, info: dict) -> None:
    store = os.environ.get("DBENCH_SHARED_NOISE")
    if not store or "error" in info:
        return
    try:
        import numpy as np

        nl = _layouts()
        os.makedirs(store, exist_ok = True)
        path = os.path.join(store, nl.store_name(req["family"], int(req["seed"]), info["canonical_shape"]))
        if not os.path.isfile(path):
            tmp = f"{path}.{os.getpid()}.tmp.npy"
            np.save(tmp, info["canonical"].numpy())
            os.replace(tmp, path)
    except Exception:  # noqa: BLE001
        pass


def _shared_event(req: dict, info: dict, stack: str, action: str, draw: int, **extra) -> dict:
    ev = {"ev": "shared_noise", "stack": stack, "action": action, "family": req.get("family"),
          "seed": req.get("seed"), "nonce": req.get("nonce"), "draw": draw}
    if "error" in info:
        ev["reason"] = info["error"]
    else:
        ev.update({k: info.get(k) for k in ("canonical_sha", "canonical_shape", "layout", "stack_shape",
                                             "roundtrip_sha", "source")})
    ev.update(extra)
    return ev


def _delivered(info: dict, out) -> dict:
    """delivered_sha (the stack's tensor back in the canonical layout) and cast_ok (== canonical rounded to the
    delivered dtype)."""
    try:
        import torch

        nl = _layouts()
        back = nl.from_stack(info["layout"], out.detach().to("cpu", dtype = torch.float32), info["canonical_shape"])
        want = info["canonical"].to(out.dtype).to(torch.float32)
        d = nl.sha16(back)
        return {"delivered_sha": d, "cast_ok": d == nl.sha16(want),
                "dtype": str(out.dtype).replace("torch.", ""), "device": str(out.device)}
    except Exception as exc:  # noqa: BLE001
        return {"delivered_sha": None, "cast_ok": None, "error": f"{type(exc).__name__}: {exc}"[:200]}


def inject_noise(shape, device = None, dtype = None, default_stack: str = "diffusers"):
    """The shared tensor for a draw of ``shape`` in this stack, or None (no request in flight, no layout, another
    shape: the stack's own draw stands and the event says why). Used by the randn_tensor hook and any stack-specific
    noise function a family's layout routes here."""
    if _compiling():
        return None
    req = _noise_request()
    if req is None:
        return None
    stack = _stack(default_stack)
    draw = _draw_index(req)
    try:
        info = _shared(req, stack)
    except Exception as exc:  # noqa: BLE001
        _emit({"ev": "shared_noise", "stack": stack, "action": "unavailable", "draw": draw,
               "reason": f"{type(exc).__name__}: {exc}"[:300]})
        return None
    if "error" in info:
        _emit(_shared_event(req, info, stack, "unavailable", draw))
        return None
    if [int(x) for x in shape] != list(info["stack_shape"]):
        _emit(_shared_event(req, info, stack, "shape_mismatch", draw, requested_shape = [int(x) for x in shape]))
        return None
    import torch

    out = info["stack_tensor"].to(device = device if device is not None else "cpu",
                                  dtype = dtype if dtype is not None else torch.float32)
    _emit(_shared_event(req, info, stack, "injected", draw, **_delivered(info, out)))
    return out


def _bline_shared(noise):
    """The baseline UI's guider: its own draw IS the canonical noise; check it (sha) against the regenerated tensor,
    replace it when it differs (same shape), store it for the other stacks. Returns the noise to sample with."""
    req = _noise_request()
    if req is None or _compiling() or getattr(noise, "is_nested", False):
        return noise
    stack = _stack("blineui")
    draw = _draw_index(req)
    try:
        info = _shared(req, "blineui")
    except Exception as exc:  # noqa: BLE001
        _emit({"ev": "shared_noise", "stack": stack, "action": "unavailable", "draw": draw,
               "reason": f"{type(exc).__name__}: {exc}"[:300]})
        return noise
    if "error" in info:
        _emit(_shared_event(req, info, stack, "unavailable", draw))
        return noise
    nl = _layouts()
    own = nl.sha16(noise)
    if draw > 0 or [int(x) for x in noise.shape] != list(info["stack_shape"]):
        # a second sampler stage (two-stage graphs) or another canvas: not the canonical draw
        _emit(_shared_event(req, info, stack, "shape_mismatch" if draw == 0 else "later_stage", draw,
                            requested_shape = [int(x) for x in noise.shape], own_sha = own))
        return noise
    action = "verified_own" if own == info["canonical_sha"] else "replaced"
    out = noise if action == "verified_own" else info["stack_tensor"].to(device = noise.device, dtype = noise.dtype)
    _store_canonical(req, info)
    _emit(_shared_event(req, info, stack, action, draw, own_sha = own, **_delivered(info, out)))
    return out


class _TorchProxy:
    """A stack module's ``torch`` global with ``randn`` routed through inject_noise: for stacks that draw their
    initial noise inline (``torch.randn((h*w, 128), generator=...)``) instead of through randn_tensor. Every other
    attribute is torch's own; a draw of another shape, or with no request in flight, is torch.randn itself."""

    def __init__(self, real, stack: str):
        self._dbench_real, self._dbench_stack = real, stack

    def __getattr__(self, name):
        return getattr(self._dbench_real, name)

    def randn(self, *size, **kw):
        if os.environ.get("DBENCH_SHARED_NOISE"):
            shape = size[0] if len(size) == 1 and isinstance(size[0], (tuple, list)) else size  # torch.Size: tuple
            try:
                shape = [int(x) for x in shape]
            except Exception:  # noqa: BLE001
                shape = None
            if shape is not None and kw.get("out") is None:
                got = inject_noise(shape, kw.get("device"),
                                   kw.get("dtype") or self._dbench_real.get_default_dtype(), self._dbench_stack)
                if got is not None:
                    return got.requires_grad_(bool(kw.get("requires_grad")))
        return self._dbench_real.randn(*size, **kw)


def _proxy_torch(stack: str):
    def patch(mod) -> None:
        real = getattr(mod, "torch", None)
        if real is None or isinstance(real, _TorchProxy):
            return
        mod.torch = _TorchProxy(real, stack)
    return patch


def _wrap_returned_noise(func_name: str, stack: str, index: "int | None" = None):
    """Wrap ``module.func_name`` (a stack's own noise function): its returned tensor (or element ``index`` of a returned
    tuple) is replaced by the shared tensor when its shape is the layout's."""
    def patch(mod) -> None:
        orig = getattr(mod, func_name, None)
        if orig is None or getattr(orig, "_dbench", False):
            return

        @functools.wraps(orig)
        def wrapped(*a, **k):
            out = orig(*a, **k)
            if not os.environ.get("DBENCH_SHARED_NOISE"):
                return out
            t = out if index is None else out[index]
            got = inject_noise(list(t.shape), t.device, t.dtype, stack) if hasattr(t, "shape") else None
            if got is None:
                return out
            if index is None:
                return got
            out = list(out)
            out[index] = got
            return tuple(out)

        wrapped._dbench = True
        setattr(mod, func_name, wrapped)
    return patch


# Stack modules that draw the initial noise themselves (not through diffusers' randn_tensor), by family layout
# (noise_layouts.FAMILIES cites the lines); patched only when DBENCH_SHARED_NOISE is set
NOISE_SITES = {
    "core.inference.diffusion_flux3": _wrap_returned_noise("reference_noise", "studio"),
    "core.inference.diffusion_moss_image": _wrap_returned_noise("bline_noise", "studio"),
    "vllm_omni.diffusion.models.flux3.flux3_conditioning": _proxy_torch("vllm_omni"),
    "sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.flux3_image": _proxy_torch("sglang"),
    "sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.krea2": _proxy_torch("sglang"),
}


# ---------------------------------------------------------------------------------------------- patches
def _patch_cuda(mod) -> None:
    sim = os.environ.get("DBENCH_SIM_TOTAL_MIB") or os.environ.get("BENCH_SIM_TOTAL_MIB")
    if not sim or getattr(mod.mem_get_info, "_dbench_sim", False):
        return
    orig, cap = mod.mem_get_info, int(sim) * 2**20

    def mem_get_info(device = None):
        f, t = orig() if device is None else orig(device)
        return f, min(t, cap)

    mem_get_info._dbench_sim = True
    mod.mem_get_info = mem_get_info
    mem = sys.modules.get("torch.cuda.memory")
    if mem is not None:
        mem.mem_get_info = mem_get_info


def _patch_bline_samplers(mod) -> None:
    guider = getattr(mod, "CFGGuider", None)
    if guider is None or getattr(guider.sample, "_dbench", False):
        return
    orig = guider.sample

    def sample(self, noise, latent_image, sampler, sigmas, *a, **k):
        _emit({"ev": "sigmas", "stack": "blineui", "sigmas": _floats(sigmas), "cfg": getattr(self, "cfg", None)})
        _emit(_noise_event("blineui", noise))
        if os.environ.get("DBENCH_SHARED_NOISE"):
            noise = _bline_shared(noise)
        return orig(self, noise, latent_image, sampler, sigmas, *a, **k)

    sample._dbench = True
    guider.sample = sample


def _patch_bline_model_base(mod) -> None:
    base = getattr(mod, "BaseModel", None)
    if base is None or getattr(base.apply_model, "_dbench", False):
        return
    orig = base.apply_model

    def apply_model(self, x, *a, **k):
        _emit({"ev": "call", "stack": "blineui", "items": int(x.shape[0]) if hasattr(x, "shape") else None,
               "cls": type(self).__name__})
        return orig(self, x, *a, **k)

    apply_model._dbench = True
    base.apply_model = apply_model


def _patch_scheduler_module(mod) -> None:
    for name in dir(mod):
        cls = getattr(mod, name)
        if not isinstance(cls, type) or cls.__module__ != mod.__name__ or "set_timesteps" not in cls.__dict__:
            continue
        orig = cls.__dict__["set_timesteps"]
        if getattr(orig, "_dbench", False):
            continue

        def make(orig, cls_name):
            # wraps: inspect.signature follows __wrapped__, and diffusers' retrieve_timesteps refuses custom sigmas
            # from a set_timesteps whose signature does not name them
            @functools.wraps(orig)
            def set_timesteps(self, *a, **k):
                out = orig(self, *a, **k)
                sig = getattr(self, "sigmas", None)
                # scheduler = the class defining set_timesteps; scheduler_type = the instance's own class (a Studio
                # subclass that only overrides step(), e.g. LTX-2.5's LTX25EulerAncestralScheduler, names its sampler)
                _emit({"ev": "sigmas", "stack": _stack("diffusers"), "sigmas": _floats(sig) if sig is not None else [],
                       "scheduler": cls_name, "scheduler_type": type(self).__name__})
                return out

            set_timesteps._dbench = True
            return set_timesteps

        setattr(cls, "set_timesteps", make(orig, name))


def _patch_torch_utils(mod) -> None:
    orig = getattr(mod, "randn_tensor", None)
    if orig is None or getattr(orig, "_dbench", False):
        return

    def randn_tensor(shape, generator = None, *a, **k):
        out = None
        if os.environ.get("DBENCH_SHARED_NOISE"):
            # randn_tensor(shape, generator, device, dtype, layout): the shared tensor in this stack's layout
            out = inject_noise(shape, k.get("device", a[0] if len(a) > 0 else None),
                               k.get("dtype", a[1] if len(a) > 1 else None))
        if out is None:
            out = orig(shape, generator, *a, **k)
        ev = _noise_event("diffusers", out)
        gen = generator[0] if isinstance(generator, (list, tuple)) and generator else generator
        ev["generator_device"] = str(getattr(gen, "device", None)) if gen is not None else None
        _emit(ev)
        return out

    randn_tensor._dbench = True
    mod.randn_tensor = randn_tensor


_INPUT_KWARGS = ("hidden_states", "sample", "x", "latents", "img", "latent_model_input")
_ENGINE_DIT_MODULES = ("sglang.multimodal_gen.runtime.models.dits", "vllm_omni.diffusion.models")
_DENOISER_SUFFIXES = ("Transformer2DModel", "Transformer3DModel", "TransformerModel", "UNet2DConditionModel",
                      "DiTModel", "Transformer")


def _patch_torch_module_hook(mod) -> None:
    """A global forward pre-hook counting top-level denoiser calls in diffusers-style stacks (Studio)."""
    if getattr(mod, "_dbench_denoiser_hook", False):
        return
    mod._dbench_denoiser_hook = True

    state = threading.local()

    def eligible(module) -> bool:
        cls = type(module)
        # diffusers-style DiTs (ModelMixin), and the engines' own DiT classes (SGLang CachableDiT, vLLM-Omni plain
        # nn.Module: Flux2Transformer2DModel, Krea2Transformer2DModel, QwenImage21Transformer2DModel ...)
        return (not cls.__module__.startswith(_ext("bline")) and cls.__name__.endswith(_DENOISER_SUFFIXES)
                and (any(b.__name__ == "ModelMixin" for b in cls.__mro__)
                     or cls.__module__.startswith(_ENGINE_DIT_MODULES)))

    def batch(args, kwargs):
        x = args[0] if args else None
        if not hasattr(x, "shape"):
            x = next((kwargs.get(k) for k in _INPUT_KWARGS if hasattr(kwargs.get(k), "shape")), None)
        return int(x.shape[0]) if hasattr(x, "shape") and len(x.shape) else None

    def pre(module, args):
        if _compiling():
            return None
        if eligible(module):
            state.depth = getattr(state, "depth", 0) + 1
        return None

    def post(module, args, kwargs, output):
        # the OUTERMOST denoiser only (a UNet's nested Transformer2DModel is not a second evaluation), batch rows
        # read from the positional OR keyword input (sample= / hidden_states= ...)
        if _compiling() or not eligible(module):
            return None
        state.depth = max(0, getattr(state, "depth", 1) - 1)
        if state.depth == 0:
            _emit({"ev": "call", "stack": "diffusers", "items": batch(args, kwargs), "cls": type(module).__name__})
        return None

    def legacy(module, args):  # torch without kwargs in global forward hooks: positional input, outer and nested
        if not _compiling() and eligible(module):
            _emit({"ev": "call", "stack": "diffusers", "items": batch(args, {}), "cls": type(module).__name__})
        return None

    try:
        mod.register_module_forward_hook(post, with_kwargs = True, always_call = True)
        mod.register_module_forward_pre_hook(pre)
    except TypeError:
        try:
            mod.register_module_forward_pre_hook(legacy)
        except Exception:  # noqa: BLE001
            pass
    except Exception:  # noqa: BLE001
        pass


def _patch_h3_sampling(mod) -> None:
    """Studio's MiniMax-H3 scheduler builds its grid in h3_simple_sigmas (its set_timesteps never reaches the stock
    one the scheduler hook wraps): emit that grid, the one res_multistep steps over."""
    orig = getattr(mod, "h3_simple_sigmas", None)
    if orig is None or getattr(orig, "_dbench", False):
        return

    @functools.wraps(orig)
    def h3_simple_sigmas(shift, steps):
        out = orig(shift, steps)
        _emit({"ev": "sigmas", "stack": "studio", "sigmas": _floats(out), "scheduler": "h3_simple_sigmas",
               "shift": float(shift)})
        return out

    h3_simple_sigmas._dbench = True
    mod.h3_simple_sigmas = h3_simple_sigmas


def _patch_save_image(mod) -> None:
    """DBENCH_PNG_COMPRESS_LEVEL overrides SaveImage's hard-coded compress_level 4; PreviewImage keeps its own."""
    cls = getattr(mod, "SaveImage", None)
    raw = os.environ.get("DBENCH_PNG_COMPRESS_LEVEL", "")
    if cls is None or getattr(cls.__init__, "_dbench", False) or not raw.strip().isdigit():
        return
    level = int(raw)
    orig = cls.__init__

    @functools.wraps(orig)
    def __init__(self, *a, **k):
        orig(self, *a, **k)
        if type(self).__init__ is __init__ and hasattr(self, "compress_level"):
            self.compress_level = level

    __init__._dbench = True
    cls.__init__ = __init__


def _targets() -> dict:
    out: dict = {}
    if os.environ.get("DBENCH_PNG_COMPRESS_LEVEL"):
        out["nodes"] = _patch_save_image  # the baseline UI's top-level nodes.py
    if os.environ.get("DBENCH_SIM_TOTAL_MIB") or os.environ.get("BENCH_SIM_TOTAL_MIB"):
        out["torch.cuda"] = _patch_cuda
    if os.environ.get("DBENCH_SHARED_NOISE"):
        out.update(NOISE_SITES)
    if os.environ.get("DBENCH_SHARED_NOISE") and not os.environ.get("DBENCH_PARITY_DUMP"):
        # shared noise without a dump (never expected: run_cell turns the dump on with it): inject, emit nothing
        out[_ext("bline.samplers")] = _patch_bline_samplers
        out["diffusers.utils.torch_utils"] = _patch_torch_utils
    if os.environ.get("DBENCH_PARITY_DUMP"):
        out[_ext("bline.samplers")] = _patch_bline_samplers  # the real package name (public copy: extnames)
        out[_ext("bline.model_base")] = _patch_bline_model_base
        out["diffusers.utils.torch_utils"] = _patch_torch_utils
        out["torch.nn.modules.module"] = _patch_torch_module_hook
        out["diffusers.schedulers.*"] = _patch_scheduler_module
        # SGLang Diffusion's own scheduler copies (runtime/models/schedulers/scheduling_*.py): its server dumped no
        # sigmas through the diffusers hook alone
        out["sglang.multimodal_gen.runtime.models.schedulers.*"] = _patch_scheduler_module
        out["core.inference.video_minimax_h3_sampling"] = _patch_h3_sampling
        # Studio's MiniMax-H3-Image scheduler (MiniMaxH3ImageScheduler.set_timesteps) lives in its own module, not
        # under diffusers.schedulers: without it the H3-Image probe dumped no sigmas in process or over HTTP
        out["core.inference.diffusion_minimax_h3_image"] = _patch_scheduler_module
    return out


def _match(name: str):
    if name in _PATCHES:
        return _PATCHES[name]
    for key, fn in _PATCHES.items():  # "<package>.*" = every <package>.scheduling_* module
        if key.endswith(".*") and name.startswith(key[:-1] + "scheduling_"):
            return fn
    return None


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target = None):
        fn = _match(name)
        if fn is None:
            return None
        sys.meta_path.remove(self)
        try:
            spec = importlib.util.find_spec(name)
        finally:
            sys.meta_path.insert(0, self)
        if spec is None or spec.loader is None or not hasattr(spec.loader, "exec_module"):
            return spec
        orig_exec = spec.loader.exec_module

        def exec_module(module):
            orig_exec(module)
            try:
                fn(module)
            except Exception:  # noqa: BLE001 - a hook must never break the app
                pass

        spec.loader.exec_module = exec_module
        return spec


def install() -> dict:
    """Install the hooks this process's environment asks for; modules already imported are patched now. Idempotent.
    Returns {target: "patched now" | "on import"}."""
    _PATCHES.update(_targets())
    state = {}
    for name, fn in _PATCHES.items():
        if name.endswith(".*"):
            prefix = name[:-1] + "scheduling_"
            mods = [m for n, m in list(sys.modules.items()) if n.startswith(prefix) and m is not None]
            for m in mods:
                try:
                    fn(m)
                except Exception:  # noqa: BLE001
                    pass
            state[name] = f"patched {len(mods)} now, rest on import"
        elif name in sys.modules:
            try:
                fn(sys.modules[name])
            except Exception:  # noqa: BLE001
                pass
            state[name] = "patched now"
        else:
            state[name] = "on import"
    if _PATCHES and not getattr(sys, _DONE, False):
        sys.meta_path.insert(0, _Finder())
        setattr(sys, _DONE, True)
    return state


def read_events(path, t0: float = 0.0, t1: float = float("inf")) -> list:
    """Events from a parity dump between t0 and t1 (wall clock), malformed lines skipped."""
    out = []
    try:
        with open(path, encoding = "utf-8") as f:
            for line in f:
                try:
                    ev = json.loads(line)
                except Exception:  # noqa: BLE001
                    continue
                if t0 <= ev.get("t", 0) <= t1:
                    out.append(ev)
    except FileNotFoundError:
        pass
    return out


def summarize(events: list) -> dict:
    """Parity evidence from one render's events: the last sigma schedule, denoiser calls and batch items, noise."""
    sig = [e for e in events if e.get("ev") == "sigmas" and e.get("sigmas")]
    calls = [e for e in events if e.get("ev") == "call"]
    noise = [e for e in events if e.get("ev") == "noise"]
    shared = [e for e in events if e.get("ev") == "shared_noise"]
    stages = []
    for e in sig:  # every stage, in order (two-stage LTX: stage 1 and stage 2); a repeated dump is one stage
        if not stages or stages[-1] != e["sigmas"]:
            stages.append(e["sigmas"])
    return {"sigmas": sig[-1]["sigmas"] if sig else None, "sigma_schedules": stages or None,
            "sigma_source": sig[-1].get("scheduler") or
            sig[-1].get("stack") if sig else None, "sigma_source_type": sig[-1].get("scheduler_type") if sig else None, "denoiser_calls": len(calls) if calls else None,
            "denoiser_items": sum(int(e.get("items") or 1) for e in calls) if calls else None,
            "denoiser_classes": sorted({e.get("cls") for e in calls if e.get("cls")}),
            "noise": noise[0] if noise else None,
            # shared initial noise (DBENCH_SHARED_NOISE): the decision on the render's first draw of the canonical
            # shape (injected / verified_own / replaced), else the first event (why nothing was injected), plus all
            "shared_noise": shared_pick(shared), "shared_noise_events": shared or None}


SHARED_OK = ("injected", "verified_own", "replaced")


def shared_pick(events: list) -> "dict | None":
    """The shared-noise event that decides a render: the first one that delivered the canonical tensor, else the first
    event (it names why nothing was shared), None when shared noise was off."""
    if not events:
        return None
    ok = [e for e in events if e.get("action") in SHARED_OK]
    pick = dict(ok[0] if ok else events[0])
    pick["injections"] = len(ok)
    return pick
