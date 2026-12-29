TITLE = "Default engine validation on Radeon"
MODE = "differential"
NEEDS = ["gpu", "rocm", "windows", "nvidia", "mlx"]
def gates(obs):
    return [(n, v.get("gpu") == 2 and v.get("platform") == "rocm" and v.get("plain") == [200, True, "None"], str(v.get("plain"))) for n,v in obs.items() if not n.startswith("_")]
def table(obs):
    return "\n".join(f"{n}: {v.get('device')} {v.get('platform')} plain={v.get('plain')} EXL3={v.get('exl3')}" for n,v in obs.items() if not n.startswith("_"))
def base_shows_defect(v):
    return v.get("exl3") == [200, True, "None"]
def head_is_fixed(v):
    return v.get("exl3") == [400, "EXL3 models do not run on the Default engine. ExLlamaV3 requires a supported NVIDIA GPU."]
