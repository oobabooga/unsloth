#!/usr/bin/env python3
"""gen_wf.py BRANCH JOB[,JOB...] OUTFILE: writes one workflow with the chosen jobs (build jobs a chosen job needs are added)."""
import sys

BR, SEL, OUTF = sys.argv[1], sys.argv[2].split(","), sys.argv[3]


def build_job(jid, title, builds):
    steps = "\n".join(f'          bash q4amd/build_linux.sh {n} {src} {be} "{tg}" {patch}; echo "build {n} rc=$?"' for n, src, be, tg, patch in builds)
    names = " ".join(n for n, *_ in builds)
    return f'''
  {jid}:
    name: "build {title} (Linux, GPU masked)"
    runs-on: [self-hosted, Linux, strix-halo, devlab-dispatch]
    timeout-minutes: 150
    env:
      HIP_VISIBLE_DEVICES: ""
      ROCR_VISIBLE_DEVICES: ""
    steps:
      - uses: actions/checkout@v4
        with: {{ persist-credentials: false }}
      - name: Preamble
        run: |
          source amd_ci/lib/preamble.sh "q4-{jid}"
      - name: Build
        timeout-minutes: 140
        run: |
          set +e
{steps}
          cd "$AMD_CI_WORK/bins" && tar czf "$AMD_CI_WORK/out/bins_{jid}.tar.gz" {names}
          ls -la "$AMD_CI_WORK/out"
          test -s "$AMD_CI_WORK/out/bins_{jid}.tar.gz"
      - name: Cleanup
        if: always()
        run: |
          set +e
          python3 "$GITHUB_WORKSPACE/amd_ci/lib/cleanup.py" --root "${{AMD_CI_WORK:-}}"
      - uses: actions/upload-artifact@v4
        if: always()
        with:
          name: bins-{jid}
          path: ${{{{ env.AMD_CI_WORK }}}}/out/bins_{jid}.tar.gz
          retention-days: 3
          if-no-files-found: warn
      - uses: actions/upload-artifact@v4
        if: always()
        with:
          name: buildlog-{jid}
          path: |
            ${{{{ env.AMD_CI_WORK }}}}/out/*.txt
            ${{{{ env.AMD_CI_WORK }}}}/out/*.log
          retention-days: 7
          if-no-files-found: warn
'''


def gpu_linux(jid, title, needs, group, models, bins, runs, timeout):
    grp = f'''
    concurrency:
      group: {group}
      cancel-in-progress: false''' if group else ""
    run_lines = "\n".join(f"          {r}" for r in runs)
    dl = f'''      - uses: actions/download-artifact@v4
        with:
          pattern: bins-*
          path: ${{{{ env.AMD_CI_WORK }}}}/artifacts
''' if needs else ""
    needs_line = f"\n    needs: [{', '.join(needs)}]\n    if: ${{{{ !cancelled() }}}}" if needs else ""
    return f'''
  {jid}:
    name: "{title}"{needs_line}
    runs-on: [self-hosted, Linux, strix-halo, devlab-dispatch]
    timeout-minutes: {timeout}{grp}
    steps:
      - uses: actions/checkout@v4
        with: {{ persist-credentials: false }}
      - name: Preamble
        run: |
          source amd_ci/lib/preamble.sh "q4-{jid}"
      - name: Hardware gate
        run: |
          set -euo pipefail
          python3 amd_ci/lib/gate.py --host-only --expect-arch gfx1151 --out "$AMD_CI_WORK/out/host.json"
{dl}      - name: Prep (models, prebuilt bins, built bins)
        timeout-minutes: 60
        run: |
          set +e
          bash q4amd/linux_prep.sh "{models}" "{bins}"
      - name: Run
        timeout-minutes: {timeout - 70}
        run: |
          set +e
{run_lines}
          ls "$AMD_CI_WORK/out"
          ls "$AMD_CI_WORK"/out/rows_*.jsonl
      - name: Cleanup
        if: always()
        run: |
          set +e
          python3 "$GITHUB_WORKSPACE/amd_ci/lib/cleanup.py" --root "${{AMD_CI_WORK:-}}"
      - uses: actions/upload-artifact@v4
        if: always()
        with:
          name: out-{jid}
          path: ${{{{ env.AMD_CI_WORK }}}}/out
          retention-days: 7
          if-no-files-found: warn
'''


def win_job(jid, title, group, models, bins, plan, timeout, rotate=0, build_patch=None):
    grp = f'''
    concurrency:
      group: {group}
      cancel-in-progress: false''' if group else ""
    pn = plan.replace(".json", "")
    build_step = ""
    if build_patch:
        build_step = f'''      - name: Build the released source and the fix (TheRock, gfx1151)
        timeout-minutes: 120
        env:
          Q4_PATCH: {build_patch}
        run: |
          $ErrorActionPreference = "Continue"
          & "$env:GITHUB_WORKSPACE\\q4amd\\win_build_hip.ps1"
          if ($LASTEXITCODE -ne 0) {{ exit 1 }}
          Get-Content -Encoding utf8 "$env:AMD_CI_WORK\\binargs_built.txt" | Add-Content -Encoding utf8 -Path "$env:AMD_CI_WORK\\binargs.txt"
          Get-Content -Encoding utf8 "$env:AMD_CI_WORK\\binargs.txt"
'''
    return f'''
  {jid}:
    name: "{title}"
    runs-on: [self-hosted, Windows, strix-halo, devlab-dispatch]
    timeout-minutes: {timeout}{grp}
    defaults:
      run:
        shell: powershell
    steps:
      - uses: actions/checkout@v4
        with: {{ persist-credentials: false }}
      - name: Preamble
        run: |
          .\\amd_ci\\lib\\preamble.ps1 -Name "q4-{jid}"
      - name: Prep (models, release bins)
        timeout-minutes: 90
        run: |
          $ErrorActionPreference = "Continue"
          Write-Host "RUNNER_NAME='$env:RUNNER_NAME'"
          & "C:\\Program Files\\Python312\\python.exe" -u "$env:GITHUB_WORKSPACE\\q4amd\\win_prep.py" --work "$env:AMD_CI_WORK" --models {models} --bins {bins}
{build_step}      - name: Crash dumps (WER LocalDumps, best effort)
        run: |
          $ErrorActionPreference = "Continue"
          $D = "$env:AMD_CI_WORK\\out\\dumps"; New-Item -ItemType Directory -Force -Path $D | Out-Null
          $K = "HKLM:\\SOFTWARE\\Microsoft\\Windows\\Windows Error Reporting\\LocalDumps\\llama-server.exe"
          try {{ New-Item -Force -Path $K | Out-Null; Set-ItemProperty -Path $K -Name DumpFolder -Value $D; Set-ItemProperty -Path $K -Name DumpType -Value 1 -Type DWord; Set-ItemProperty -Path $K -Name DumpCount -Value 10 -Type DWord; Write-Host "LocalDumps set: $D" }} catch {{ Write-Host "LocalDumps not set: $_" }}
          whoami /groups | Select-String -Pattern "S-1-16-12288|Administrators" | ForEach-Object {{ Write-Host "$_" }}
      - name: Run
        timeout-minutes: {timeout - 100}
        run: |
          $ErrorActionPreference = "Continue"
          $W = $env:AMD_CI_WORK
          & "C:\\Program Files\\Python312\\python.exe" -u "$env:GITHUB_WORKSPACE\\q4amd\\q4run.py" --plan "$env:GITHUB_WORKSPACE\\q4amd\\plans\\{plan}" `
            --binargs-file "$W\\binargs.txt" --vars-file "$W\\vars.txt" --out "$W\\out\\rows_{pn}.jsonl" --logdir "$W\\out\\logs_{pn}" --rotate {rotate}
          if (-not (Test-Path "$W\\out\\rows_{pn}.jsonl")) {{ exit 1 }}
      - name: Remove the LocalDumps key
        if: always()
        run: |
          $ErrorActionPreference = "Continue"
          Remove-Item -Force -Path "HKLM:\\SOFTWARE\\Microsoft\\Windows\\Windows Error Reporting\\LocalDumps\\llama-server.exe" -ErrorAction SilentlyContinue
      - uses: actions/upload-artifact@v4
        if: always()
        with:
          name: out-{jid}
          path: ${{{{ env.AMD_CI_WORK }}}}\\out
          retention-days: 7
          if-no-files-found: warn
'''


TG = "llama-bench llama-server llama-perplexity test-backend-ops"
P0 = "up:dd099a6bf30c50627f6ae18915fbb687539a704d"
P1 = "up:278a89cb787c1d2b4cff9748b1df9cfd2aa69976"
BUILDS = {
    "b_up": ("upstream sync-warp pair (HIP)", [("P0hip", P0, "hip", "llama-bench", ""), ("P1hip", P1, "hip", "llama-bench", "")]),
    "b_mixhip": ("prebuilt source +/- fix (HIP)", [("M0hip", "mix", "hip", TG, ""), ("M1hip", "mix", "hip", TG, "mixfix.diff")]),
    "b_mixvk": ("prebuilt source +/- fix (Vulkan)", [("M0vk", "mix", "vk", TG, ""), ("M1vk", "mix", "vk", TG, "mixfix.diff")]),
    "b_forkhip": ("fork int3 (HIP)", [("int3hip", "tar:int3.tar.xz", "hip", TG, "")]),
    "b_forkvk": ("fork int3 +/- fix (Vulkan)", [("int3vk", "tar:int3.tar.xz", "vk", TG, ""), ("q4vk", "tar:int3.tar.xz", "vk", TG, "q4amd_vk.diff")]),
}
GPU = {
    "correct": (lambda: gpu_linux("correct", "Linux correctness: test-backend-ops, KLD, 496K crash matrix (shared GPU)",
                                  ["b_mixhip", "b_mixvk", "b_forkvk"], None, "q4 q2", "ovk orocm uvk",
                                  ["bash q4amd/linux_run.sh l_correct.json", "bash q4amd/linux_run.sh l_crash.json"], 300),
                ["b_mixhip", "b_mixvk", "b_forkvk"]),
    "bench": (lambda: gpu_linux("bench", "Linux timing: sync-warp pair, ROCm vs Vulkan, fusion, MTP (exclusive)",
                                ["b_up", "b_mixhip", "b_mixvk", "b_forkhip", "b_forkvk"], "amd-ci-gfx1151-gpu", "q4 q36", "orocm ovk urocm uvk",
                                ["bash q4amd/linux_run.sh l_ws2.json", "bash q4amd/linux_run.sh l_ws3.json 3",
                                 "bash q4amd/linux_run.sh l_ws3_perflog.json", "bash q4amd/linux_run.sh l_ws5.json",
                                 "bash q4amd/linux_run.sh l_ws4.json", "bash q4amd/linux_prof.sh"], 355),
              ["b_up", "b_mixhip", "b_mixvk", "b_forkhip", "b_forkvk"]),
    "wcrash": (lambda: win_job("wcrash", "Windows Vulkan 496K warmup crash matrix (shared)", None, "q2", "ovk,orocm,uvk", "w_crash.json", 240), []),
    "wbench": (lambda: win_job("wbench", "Windows timing: ROCm vs Vulkan, MTP (exclusive Windows group)", "amd-ci-gfx1151-gpu-windows", "q4",
                               "ovk,orocm,uvk,urocm", "w_bench.json", 300), []),
}
for k in range(6):
    GPU["hg4_%d" % k] = ((lambda k=k: win_job("hg4_%d" % k, "Windows HIP graphs crash, Qwen4 Q4_K_XL, job %d (shared)" % k, None, "q4",
                                              "orocm", "w_hg_q4.json", 300, rotate=k)), [])
for k in range(4):
    GPU["hg38_%d" % k] = ((lambda k=k: win_job("hg38_%d" % k, "Windows HIP graphs crash, Qwen3.8-27B, job %d (shared)" % k, None, "q38",
                                               "orocm,orocm827", "w_hg_q38.json", 300, rotate=k)), [])
for k in range(6):
    GPU["hg2_%d" % k] = ((lambda k=k: win_job("hg2_%d" % k, "Windows HIP graphs crash under memory pressure, base vs fix, job %d (shared)" % k,
                                              None, "q4", "orocm", "w_hg2.json", 330, rotate=k, build_patch="hgfix_mix.diff")), [])
for k in range(4):
    GPU["p3_%d" % k] = ((lambda k=k: win_job("p3_%d" % k, "Windows prebuilt ROCm under VRAM pressure, graphs on vs off, job %d (shared)" % k,
                                             None, "q4", "orocm,ovk", "w_p3.json", 240, rotate=2 * k)), [])
GPU["wgem"] = (lambda: win_job("wgem", "Windows gemma-4 FA on/off ROCm vs Vulkan (shared)", None, "gem", "orocm,ovk", "w_gem.json", 120), [])
GPU["lgem"] = (lambda: gpu_linux("lgem", "Linux gemma-4 FA on/off ROCm vs Vulkan (shared GPU)", [], None, "gem", "orocm ovk urocm",
                                 ["bash q4amd/linux_run.sh l_gem.json"], 150), [])
GPU["wr5"] = (lambda: win_job("wr5", "Windows R9700 load fix on gfx1151: base vs staged on / off (shared)", None, "q4", "orocm", "r5.json", 240,
                               build_patch="r9700.diff").replace("--rotate 0", "--rotate 0 --reps 2"), [])
GPU["lr5"] = (lambda: gpu_linux("lr5", "Linux R9700 load fix on gfx1151: base vs staged on / off (shared GPU)", [], None, "q4", "",
                                ['bash q4amd/build_linux.sh mbase mix hip "llama-server llama-bench"',
                                 'bash q4amd/build_linux.sh mfix mix hip "llama-server llama-bench" r9700.diff',
                                 'for d in "$AMD_CI_WORK"/bins/*/; do [ -x "$d/llama-server" ] && echo "--bin=$(basename "$d")=${d%/}" >> "$AMD_CI_WORK/binargs.txt"; done',
                                 'cat "$AMD_CI_WORK/binargs.txt"',
                                 'bash q4amd/linux_run.sh r5.json 2'], 240), [])
need = []
for s in SEL:
    if s in GPU:
        need += [b for b in GPU[s][1] if b not in need]
jobs = "".join(build_job(b, *BUILDS[b]) for b in need) + "".join(GPU[s][0]() for s in SEL if s in GPU)
head = f'''name: "AMD CI: Qwen4-35B-A3B on gfx1151 ({BR})"

# Hand-assembled from the amd_ci templates (r273 / llama268 shape): llama.cpp binaries, not an unsloth PR, so no states.py.
# Build jobs run with the GPU masked; timing jobs hold the exclusive group; correctness / crash jobs are shared-GPU.

on:
  push:
    branches: [{BR}]
  workflow_dispatch:

permissions:
  contents: read

jobs:

  linux-control:
    name: "linux control (selector diagnosis)"
    runs-on: [self-hosted, Linux, strix-halo, devlab-dispatch]
    timeout-minutes: 10
    env:
      HIP_VISIBLE_DEVICES: ""
      ROCR_VISIBLE_DEVICES: ""
    steps:
      - name: Report which machine answered
        run: |
          set +e
          echo "machine: $(uname -n)"
'''
open(OUTF, "w", encoding="utf-8").write(head + jobs)
print(OUTF, need, SEL)
