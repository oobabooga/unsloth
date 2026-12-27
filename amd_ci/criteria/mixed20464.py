# SPDX-License-Identifier: AGPL-3.0-only
TITLE = "Mixed-host installer routes (simulated inventories), real ROCm install and tensor control"
MODE = "differential"
NEEDS = ["gpu", "rocm", "integrated_gpu", "nvidia", "multi_gpu", "windows"]
KEYS = ("os","gpu_total","hip","installed","native_nvidia_probe","implicit","automatic_hip","explicit","repair","discrete","strix","device")

def gates(obs):
    return [(name + " real GPU, ROCm and complete routes",
             data.get("_probe_rc",0)==0 and data.get("gpu_total")==8 and bool(data.get("hip")) and
             data.get("installed") is True and all(k in data for k in KEYS), str(data.get("hip")))
            for name,data in obs.items() if not name.startswith("_")]

def table(obs):
    return "\n".join(["|state|"+"|".join(KEYS)+"|","|---"*(len(KEYS)+1)+"|"] +
        ["|"+n+"|"+"|".join(str(o.get(k)) for k in KEYS)+"|" for n,o in obs.items() if not n.startswith("_")])

def base_shows_defect(data):
    return all(data[k] is True for k in KEYS[5:-1])

def head_is_fixed(data):
    return data["implicit"] is False and data["automatic_hip"] is False and all(data[k] is True for k in KEYS[7:-1])
