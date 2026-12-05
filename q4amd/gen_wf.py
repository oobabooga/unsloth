#!/usr/bin/env python3
"""gen_wf.py BRANCH OUT: Qwen3.8-27B + Flash-Next gfx1151 timing (Linux + Windows: prebuilt ROCm/Vulkan, upstream ROCm/Vulkan), exclusive groups."""
import sys

BR, OUTF = sys.argv[1], sys.argv[2]
TG = "llama-server llama-bench"




head = f'''name: "AMD CI: Qwen3.8-27B + Qwen3.8-Flash-Next on gfx1151 ({BR})"

# Hand-assembled from the amd_ci templates (q4amd round shape): llama.cpp binaries, not an unsloth PR.
# Build jobs run with the GPU masked; both timing jobs hold the exclusive groups.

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
jobs = '''
  lbench:
    name: "Linux timing: Qwen3.8-27B + Flash-Next, prebuilt ROCm / Vulkan, upstream (exclusive)"
    runs-on: [self-hosted, Linux, strix-halo, devlab-dispatch]
    timeout-minutes: 355
    concurrency:
      group: amd-ci-gfx1151-gpu
      cancel-in-progress: false
    steps:
      - uses: actions/checkout@v4
        with: { persist-credentials: false }
      - name: Preamble
        run: |
          source amd_ci/lib/preamble.sh "q38-lbench"
      - name: Hardware gate
        run: |
          set -euo pipefail
          python3 amd_ci/lib/gate.py --host-only --expect-arch gfx1151 --out "$AMD_CI_WORK/out/host.json"
      - name: Run
        timeout-minutes: 340
        run: |
          set +e
          python3 -u q4amd/q38drive.py --work "$AMD_CI_WORK" --bins orocm,ovk,urocm,uvk --wiki q4amd/wiki.test.raw
          rm -rf "$AMD_CI_WORK/models"
          ls -la "$AMD_CI_WORK/out"
      - name: Cleanup
        if: always()
        run: |
          set +e
          rm -rf "${AMD_CI_WORK:-/nonexistent}/models"
          python3 "$GITHUB_WORKSPACE/amd_ci/lib/cleanup.py" --root "${AMD_CI_WORK:-}"
      - uses: actions/upload-artifact@v4
        if: always()
        with:
          name: out-lbench
          path: ${{ env.AMD_CI_WORK }}/out
          retention-days: 7
          if-no-files-found: warn

  wbench:
    name: "Windows timing: Qwen3.8-27B + Flash-Next, prebuilt ROCm / Vulkan, upstream (exclusive Windows group)"
    runs-on: [self-hosted, Windows, strix-halo, devlab-dispatch]
    timeout-minutes: 355
    concurrency:
      group: amd-ci-gfx1151-gpu-windows
      cancel-in-progress: false
    defaults:
      run:
        shell: powershell
    steps:
      - uses: actions/checkout@v4
        with: { persist-credentials: false }
      - name: Preamble
        run: |
          .\\amd_ci\\lib\\preamble.ps1 -Name "q38-wbench"
      - name: Run
        timeout-minutes: 340
        run: |
          $ErrorActionPreference = "Continue"
          Write-Host "RUNNER_NAME='$env:RUNNER_NAME'"
          & "C:\\Program Files\\Python312\\python.exe" -u "$env:GITHUB_WORKSPACE\\q4amd\\q38drive.py" --work "$env:AMD_CI_WORK" --bins orocm,ovk,urocm,uvk --wiki "$env:GITHUB_WORKSPACE\\q4amd\\wiki.test.raw"
          Remove-Item -Recurse -Force -ErrorAction SilentlyContinue "$env:AMD_CI_WORK\\models"
          Get-ChildItem "$env:AMD_CI_WORK\\out"
      - name: Cleanup models
        if: always()
        run: |
          $ErrorActionPreference = "Continue"
          if ($env:AMD_CI_WORK) { Remove-Item -Recurse -Force -ErrorAction SilentlyContinue "$env:AMD_CI_WORK\\models" }
      - uses: actions/upload-artifact@v4
        if: always()
        with:
          name: out-wbench
          path: ${{ env.AMD_CI_WORK }}\\out
          retention-days: 7
          if-no-files-found: warn
'''
open(OUTF, "w", encoding="utf-8").write(head + jobs)
print(OUTF)
