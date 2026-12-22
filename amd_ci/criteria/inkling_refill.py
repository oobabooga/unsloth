"""Base: Studio leaves the refill on and the affected file's logprobs differ from the refill-off run. Head: they match."""

TITLE = "Inkling-2-Mini UD-IQ2_XXS: expert cache refill on the published ROCm build"
MODE = "differential"
NEEDS = ["rocm", "gpu", "integrated_gpu", "discrete_gpu", "nvidia", "linux", "windows"]
AA, OFF = "studio vs studio2", "studio vs refill_off"


def _st(obs):
    return {n: v for n, v in obs.items() if not n.startswith("_")}


def _same(c):
    return bool(c) and c["positions"] > 0 and c["bit_identical"] == c["positions"]


def _runs(v):
    return v.get("runs") or {}


def gates(obs):
    s = _st(obs)
    ready = {n: {k: (r["ready"], r["rocm_buffer"], r["n_prompt"]) for k, r in _runs(v).items()} for n, v in s.items()}
    aa = {n: (v.get("cmp") or {}).get(AA) for n, v in s.items()}
    return [
        ("every server ready and complete on ROCm",
         bool(ready) and all(v and all(a and b and len(c) == 4 for a, b, c in v.values()) for v in ready.values()), str(ready)),
        ("A/A: the same launch twice is bit identical", bool(aa) and all(_same(c) for c in aa.values()), str(aa)),
    ]


def table(obs):
    rows = ["| state | Studio env | pair | positions | bit identical | mean KL | max KL | top-1 flips |", "|---|---|---|---|---|---|---|---|"]
    for n, v in _st(obs).items():
        for k, c in (v.get("cmp") or {}).items():
            rows.append(f"| {n} | {v.get('studio_env')} | {k} | {c['positions']} | {c['bit_identical']} | {c['mean_kl']} | {c['max_kl']} | {c['top1_flips']} |")
    return "\n".join(rows)


def base_shows_defect(b):
    return not b.get("studio_env") and not _same(b["cmp"][OFF])


def head_is_fixed(h):
    return h.get("studio_env") == {"LLAMA_MOE_CACHE_SEED": "0"} and _same(h["cmp"][OFF])
