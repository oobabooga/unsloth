"""Informational: ggml Q4_K repack GEMM on AVX-VNNI, with and without patch 0084."""
TITLE = "ggml CPU alderlake variant: AVX-VNNI Q4_K repack GEMM"
MODE = "differential"
DIAGNOSTIC = True
NEEDS = []


def gates(obs): return [("ran", bool((obs.get("base") or {}).get("e2e")) and not (obs.get("base") or {}).get("error"), str((obs.get("base") or {}).get("error"))[-300:])]
def base_shows_defect(b): return True, "diagnostic"
def head_is_fixed(h): return True, "diagnostic"
def table(obs): return "\n".join(str(x) for x in (obs.get("base") or {}).get("e2e", []))
