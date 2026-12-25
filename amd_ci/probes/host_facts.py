"""Read-only facts of a machine with a Radeon card, one per line, so that two machines can be compared with diff. argv: OUT"""
import glob, json, os, re, subprocess, sys
r = {}
def rd(p):
    try: return open(p, errors = "replace").read().strip()
    except Exception as e: return f"<{type(e).__name__}>"
def sh(c):
    try: p = subprocess.run(c, shell = True, capture_output = True, text = True, timeout = 40); return (p.stdout + p.stderr).strip()
    except Exception as e: return f"<{type(e).__name__}>"
r["kernel"], r["cmdline"], r["os"] = os.uname().release + " " + os.uname().version, rd("/proc/cmdline"), sh("grep PRETTY /etc/os-release"); r["amdgpu module"] = rd("/sys/module/amdgpu/version") + " src " + rd("/sys/module/amdgpu/srcversion")
r["amdgpu modinfo"] = sh("modinfo amdgpu | grep -E '^(filename|version|srcversion|vermagic)'; ls -d /usr/src/amdgpu* 2>/dev/null; dpkg -l 2>/dev/null | grep -iE 'amdgpu-(dkms|core)|linux-firmware' | tr -s ' ' | cut -c1-120")
r["cpu"] = sh("grep -m1 'model name' /proc/cpuinfo; nproc"); r["board"] = {k: rd("/sys/class/dmi/id/" + k) for k in ("board_vendor", "board_name", "bios_version", "bios_date")}; r["ram"] = sh("grep -E 'MemTotal|MemAvailable|SwapTotal|SwapFree' /proc/meminfo")
r["iommu groups"] = len(glob.glob("/sys/kernel/iommu_groups/*")); r["amdgpu parameters"] = {os.path.basename(p): rd(p) for p in sorted(glob.glob("/sys/module/amdgpu/parameters/*"))}
for c in sorted(glob.glob("/sys/class/drm/card[0-9]*/device")):
    if rd(c + "/vendor") != "0x1002": continue
    k = {f: rd(f"{c}/{f}") for f in ("device", "subsystem_vendor", "subsystem_device", "revision", "vbios_version", "current_link_speed", "current_link_width", "max_link_speed", "max_link_width", "mem_info_vram_total", "mem_info_vis_vram_total", "mem_info_gtt_total", "mem_info_vram_vendor", "power_dpm_force_performance_level", "pp_od_clk_voltage", "pp_dpm_sclk", "pp_dpm_mclk", "pp_dpm_pcie", "aer_dev_correctable", "aer_dev_nonfatal", "aer_dev_fatal", "resource", "iommu_group/type", "pcie_replay_count")}
    k["ras"] = {os.path.basename(p): rd(p) for p in glob.glob(c + "/ras/*_err_count")}; k["fw"] = {os.path.basename(p): rd(p) for p in sorted(glob.glob(c + "/fw_version/*"))}; k["hwmon"] = {os.path.basename(p): rd(p) for p in sorted(glob.glob(c + "/hwmon/hwmon*/*")) if re.search(r"(power|temp|in|freq)\d?.*(cap|input|crit|average|label)", p)}
    up, k["bridges"] = os.path.realpath(c), []
    while (up := os.path.dirname(up)).count("/") > 3: k["bridges"].append([os.path.basename(up), rd(up + "/current_link_speed"), rd(up + "/current_link_width"), rd(up + "/vendor") + rd(up + "/device")])
    r["card " + os.path.basename(os.path.realpath(c))] = k
r["smi"] = sh("which amd-smi rocm-smi; amd-smi version; amd-smi firmware; amd-smi metric --ecc --pcie --power --temperature; amd-smi static --vbios --board --limit --driver") or sh("rocm-smi -a"); r["kfd"] = sh("cat /sys/class/kfd/kfd/topology/nodes/*/properties | grep -E 'fw_version|sdma|capability|vendor_id|device_id|num_sdma|local_mem'")
r["dmesg"] = sh("dmesg 2>&1 | grep -iE 'amdgpu|pcie|aer|iommu' | tail -60"); r["wheel"] = sh("pip freeze 2>/dev/null | grep -iE 'rocm|torch|triton'"); r["env"] = {k: v for k, v in os.environ.items() if k.startswith(("HSA", "HIP", "GPU_", "ROC", "AMD"))}
import torch; p = torch.cuda.get_device_properties(0); r["torch"] = [torch.__version__, torch.version.hip, str(p)]
import time   # copies there and back, each compared, with pinned and plain memory
x = torch.randint(0, 255, (64 << 20,), dtype = torch.uint8, device = "cuda")
for pin in (True, False):
    h = torch.empty(x.shape, dtype = torch.uint8, pin_memory = pin); y = torch.empty_like(x); bad = 0; a = b = 0.0
    for i in range(150):
        x.add_(1); torch.cuda.synchronize(); t = time.time(); h.copy_(x, non_blocking = pin); torch.cuda.synchronize(); a += time.time() - t; y.zero_(); torch.cuda.synchronize(); t = time.time(); y.copy_(h, non_blocking = pin); torch.cuda.synchronize(); b += time.time() - t; bad += int(not torch.equal(x, y))
    r["copies " + ("pinned" if pin else "plain")] = {"wrong of 150": bad, "to host GB/s": round(150 * x.numel() / a / 1e9, 1), "to card GB/s": round(150 * x.numel() / b / 1e9, 1)}
json.dump(r, open(sys.argv[1], "w"), indent = 1, sort_keys = True); print("FACTS", json.dumps({k: r[k] for k in ("kernel", "amdgpu module", "amdgpu modinfo", "copies pinned", "copies plain", "iommu groups")} | {"vbios": [v.get("vbios_version") for k, v in r.items() if k.startswith("card ")]}), flush = True)
