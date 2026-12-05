#!/usr/bin/env python3
"""gen_wf2.py BRANCH OUTFILE: amd-ci-q4rdna workflow (session decay, MTP sweep, Vulkan 496K crash)."""
import sys

BR, OUTF = sys.argv[1], sys.argv[2]
PY = r'& "C:\Program Files\Python312\python.exe" -u'


def win(jid, title, group, models, bins, run_cmd, timeout):
    grp = f"\n    concurrency:\n      group: {group}\n      cancel-in-progress: false" if group else ""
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
          .\\amd_ci\\lib\\preamble.ps1 -Name "q4r-{jid}"
      - name: Prep (models, release bins)
        timeout-minutes: 60
        run: |
          $ErrorActionPreference = "Continue"
          Write-Host "RUNNER_NAME='$env:RUNNER_NAME'"
          {PY} "$env:GITHUB_WORKSPACE\\q4amd\\win_prep.py" --work "$env:AMD_CI_WORK" --models {models} --bins {bins}
          Get-CimInstance Win32_VideoController | Select-Object Name, DriverVersion, DriverDate | Format-List | Out-String | Add-Content -Encoding utf8 -Path "$env:AMD_CI_WORK\\out\\prep.txt"
          Get-CimInstance Win32_OperatingSystem | Select-Object Caption, BuildNumber, TotalVisibleMemorySize | Format-List | Out-String | Add-Content -Encoding utf8 -Path "$env:AMD_CI_WORK\\out\\prep.txt"
      - name: Crash dumps (WER LocalDumps, best effort)
        run: |
          $ErrorActionPreference = "Continue"
          $D = "$env:AMD_CI_WORK\\out\\dumps"; New-Item -ItemType Directory -Force -Path $D | Out-Null
          $K = "HKLM:\\SOFTWARE\\Microsoft\\Windows\\Windows Error Reporting\\LocalDumps\\llama-server.exe"
          try {{ New-Item -Force -Path $K | Out-Null; Set-ItemProperty -Path $K -Name DumpFolder -Value $D; Set-ItemProperty -Path $K -Name DumpType -Value 1 -Type DWord; Set-ItemProperty -Path $K -Name DumpCount -Value 10 -Type DWord; Write-Host "LocalDumps set: $D" }} catch {{ Write-Host "LocalDumps not set: $_" }}
      - name: Run
        timeout-minutes: {timeout - 75}
        run: |
          $ErrorActionPreference = "Continue"
          $W = $env:AMD_CI_WORK
{run_cmd}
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


def q4run_cmd(plan, extra=""):
    pn = plan.replace(".json", "")
    return f'''          {PY} "$env:GITHUB_WORKSPACE\\q4amd\\q4run.py" --plan "$env:GITHUB_WORKSPACE\\q4amd\\plans\\{plan}" `
            --binargs-file "$W\\binargs.txt" --vars-file "$W\\vars.txt" --out "$W\\out\\rows_{pn}.jsonl" --logdir "$W\\out\\logs_{pn}" {extra}
          if (-not (Test-Path "$W\\out\\rows_{pn}.jsonl")) {{ exit 1 }}'''


def q4dev_cmd(only):
    return f'''          $env:Q4D_BINS = "$W\\binargs.txt"; $env:Q4D_MODELS = "$W\\models"; $env:Q4D_LOAD_S = "1200"
          $env:Q4D_TEXT = "$env:GITHUB_WORKSPACE\\q4amd\\wiki.test.raw"
          {PY} "$env:GITHUB_WORKSPACE\\q4amd\\q4dev.py" "$env:GITHUB_WORKSPACE\\q4amd\\plans\\w_sess.json" --only "{only}" --out "$W\\out\\sess" 2>&1 | Tee-Object -FilePath "$W\\out\\sess_console.txt"
          if (-not (Test-Path "$W\\out\\sess\\res.jsonl")) {{ exit 1 }}'''


def linux_mtp():
    return '''
  lmtp:
    name: "Linux MTP 0/1/2 decode, ROCm vs Vulkan prebuilt, 3 rotated reps (shared: one job per machine)"
    runs-on: [self-hosted, Linux, strix-halo, devlab-dispatch]
    timeout-minutes: 200
    steps:
      - uses: actions/checkout@v4
        with: { persist-credentials: false }
      - name: Preamble
        run: |
          source amd_ci/lib/preamble.sh "q4r-lmtp"
      - name: Hardware gate
        run: |
          set -euo pipefail
          python3 amd_ci/lib/gate.py --host-only --expect-arch gfx1151 --out "$AMD_CI_WORK/out/host.json"
      - name: Prep (models, prebuilt bins)
        timeout-minutes: 60
        run: |
          set +e
          bash q4amd/linux_prep.sh "q4" "orocm ovk"
      - name: Run
        timeout-minutes: 130
        run: |
          set +e
          bash q4amd/linux_run.sh l_mtp.json 3
          ls "$AMD_CI_WORK"/out/rows_*.jsonl
      - name: Cleanup
        if: always()
        run: |
          set +e
          python3 "$GITHUB_WORKSPACE/amd_ci/lib/cleanup.py" --root "${AMD_CI_WORK:-}"
      - uses: actions/upload-artifact@v4
        if: always()
        with:
          name: out-lmtp
          path: ${{ env.AMD_CI_WORK }}/out
          retention-days: 7
          if-no-files-found: warn
'''


jobs = (win("wsA", "Windows ROCm 15-turn session, MTP 2, graphs on vs off (shared)", None, "q4,mmp", "orocm", q4dev_cmd("mtp2"), 230)
        + win("wsB", "Windows ROCm 15-turn session, MTP off, graphs on vs off (shared)", None, "q4,mmp", "orocm", q4dev_cmd("nomtp"), 230)
        + win("wmtp", "Windows MTP 0/1/2 decode, ROCm vs Vulkan prebuilt, 3 rotated reps (shared: one job per machine)", None, "q4",
              "orocm,ovk", q4run_cmd("w_mtp.json", "--reps 3"), 200)
        + win("wcr0", "Windows Vulkan 496K warmup crash, reporter config, box 1 (shared)", None, "q2,mmp", "ovk", q4run_cmd("w_crash2.json", "--rotate 0"), 150)
        + win("wcr1", "Windows Vulkan 496K warmup crash, reporter config, box 2 (shared)", None, "q2,mmp", "ovk", q4run_cmd("w_crash2.json", "--rotate 5"), 150)
        + linux_mtp())
head = f'''name: "AMD CI: Qwen4-35B-A3B RDNA items on gfx1151 ({BR})"

# Hand-assembled from the amd_ci templates (r273 / llama268 shape): llama.cpp release binaries, not an unsloth PR, so no states.py.
# All jobs shared-GPU (exclusive queues are hours deep): one job per machine, runner names recorded, 3 rotated reps give the spread.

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
print(OUTF)
