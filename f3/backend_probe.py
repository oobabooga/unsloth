#!/usr/bin/env python3
"""backend_probe.py STUDIO_DIR: which llama.cpp bundle unsloth main's installer (studio/install_llama_prebuilt.py) picks on this host:
detect_host() and the AMD Vulkan routing predicates, no download. Also as setup.sh / setup.ps1 call it with the forwarded gfx (gfx1151)."""
import json, os, sys
sys.path.insert(0, sys.argv[1])
import install_llama_prebuilt as I  # noqa: E402
out = {}
for label, kw in (("plain", {}), ("rocm_forwarded", {"gfx": "gfx1151"})):
    try:
        if kw:
            os.environ["UNSLOTH_ROCM_GFX_ARCH"] = kw["gfx"]
        h = I.detect_host()
        if kw and hasattr(h, "_replace"):
            pass
        r = {"host": {k: (v if isinstance(v, (bool, int, str, type(None), list)) else str(v)) for k, v in vars(h).items()} if hasattr(h, "__dict__") else str(h)}
        for fn in ("_active_rocm_gfx_target", "_should_prefer_vulkan_for_amd_igpu", "_should_auto_vulkan_for_amd_linux", "_amd_vulkan_icd_present"):
            f = getattr(I, fn, None)
            if f:
                try:
                    r[fn] = f(h) if fn != "_amd_vulkan_icd_present" else f()
                except Exception as e:
                    r[fn] = "ERR %r" % e
        try:
            r["route"] = [str(x) for x in I._route_to_vulkan_prebuilt(h, I.DEFAULT_PUBLISHED_REPO, "latest", force_cpu=False)[1:]]
        except Exception as e:
            r["route"] = "ERR %r" % e
        out[label] = r
    except Exception as e:
        out[label] = "ERR %r" % e
print(json.dumps(out, indent=1, default=str))
