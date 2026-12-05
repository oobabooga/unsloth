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
    return f'''
  {jid}:
    name: "{title}"
    needs: [{", ".join(needs)}]
    if: ${{{{ !cancelled() }}}}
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
      - uses: actions/download-artifact@v4
        with:
          pattern: bins-*
          path: ${{{{ env.AMD_CI_WORK }}}}/artifacts
      - name: Prep (models, prebuilt bins, built bins)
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


def win_job(jid, title, group, models, bins, plan, timeout):
    grp = f'''
    concurrency:
      group: {group}
      cancel-in-progress: false''' if group else ""
    pn = plan.replace(".json", "")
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
      - name: Run
        timeout-minutes: {timeout - 100}
        run: |
          $ErrorActionPreference = "Continue"
          $W = $env:AMD_CI_WORK
          & "C:\\Program Files\\Python312\\python.exe" -u "$env:GITHUB_WORKSPACE\\q4amd\\q4run.py" --plan "$env:GITHUB_WORKSPACE\\q4amd\\plans\\{plan}" `
            --binargs-file "$W\\binargs.txt" --vars-file "$W\\vars.txt" --out "$W\\out\\rows_{pn}.jsonl" --logdir "$W\\out\\logs_{pn}"
          if (-not (Test-Path "$W\\out\\rows_{pn}.jsonl")) {{ exit 1 }}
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
