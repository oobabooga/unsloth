"""Observe: which audio.cpp build studio/setup.sh leaves on an AMD host without Vulkan, and after Vulkan is installed."""
import argparse, json, re, subprocess, sys
from pathlib import Path

INNER = r'''
set -e
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq >/dev/null; apt-get install -y -qq python3 ca-certificates libgomp1 >/dev/null 2>&1
SCRIPT_DIR=/repo/studio; UNSLOTH_HOME=/home_u; _RUNTIME_ROOT_IS_CUSTOM=false; C_WARN=WARN; mkdir -p $UNSLOTH_HOME
_is_verbose(){ return 1; }; step(){ echo "STEP[$1] $2 ${3:-}"; }; verbose_substep(){ :; }; python(){ python3 "$@"; }
_filter_download_output(){ cat; }
block="$(awk '/^AUDIO_CPP_DIR="\$UNSLOTH_HOME\/audio.cpp"$/{p=1} /^_print_llama_gpu_notes\(\)/{p=0} p' $SCRIPT_DIR/setup.sh)"
test -n "$block"
rec=$UNSLOTH_HOME/audio.cpp/UNSLOTH_AUDIO_CPP_PREBUILT_INFO.json
run(){ echo "@@RUN $1"; eval "$block"; python3 -c "import json;print('@@REC '+json.dumps(json.load(open('$rec'))))"; }
run no_vulkan
run no_vulkan_again
apt-get install -y -qq libvulkan1 mesa-vulkan-drivers >/dev/null 2>&1
run vulkan_installed
run vulkan_installed_again
echo "@@RUN devices"; $(find $UNSLOTH_HOME/audio.cpp -name audiocpp_server) --list-devices 2>&1 || true
'''
# A host without a GPU device but with the Vulkan bundle: what the ROCm image looks like without --device.
NOGPU = r'''
set -e
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq >/dev/null; apt-get install -y -qq python3 ca-certificates libgomp1 libvulkan1 mesa-vulkan-drivers >/dev/null 2>&1
python3 /repo/studio/install_audio_cpp_prebuilt.py --install-dir /home_u/audio.cpp --accelerator vulkan >/dev/null 2>&1
echo "@@RUN nogpu_devices"; $(find /home_u/audio.cpp -name audiocpp_server) --list-devices 2>&1; echo "@@RC $?"
'''

def docker(tree, script, *flags):
    p = subprocess.run(["docker", "run", "--rm", *flags, "-v", f"{tree}:/repo:ro", "-e", "PYTHONDONTWRITEBYTECODE=1",
                        "ubuntu:26.04", "bash", "-c", script], capture_output=True, text=True, timeout=1500)
    return p.returncode, p.stdout + "\n" + p.stderr[-3000:]

ap = argparse.ArgumentParser()
ap.add_argument("--state", required=True); ap.add_argument("--checkout", required=True, type=Path); ap.add_argument("--out", required=True, type=Path)
a, _ = ap.parse_known_args()
rc, log = docker(a.checkout.resolve(), INNER, "--device", "/dev/dri")
runs = {}
for part in log.split("@@RUN ")[1:]:
    name, _, body = part.partition("\n")
    m = re.search(r"@@REC (.*)", body)
    r = json.loads(m.group(1)) if m else {}
    runs[name.strip()] = {"steps": re.findall(r"STEP\[.*", body), "record": {k: r.get(k) for k in ("asset", "backend", "detected_accelerator", "vulkan_unusable", "installed_at_utc")}}
devices = log.split("@@RUN devices")[-1] if "@@RUN devices" in log else ""
obs = {"state": a.state, "rc": rc, "runs": runs, "devices": devices[:800], "log": log[-6000:]}
nrc, nlog = docker(a.checkout.resolve(), NOGPU)
obs["nogpu"] = {"rc": nrc, "log": nlog[-1500:]}
a.out.write_text(json.dumps(obs, indent=2), encoding="utf-8")
sys.exit(0)
