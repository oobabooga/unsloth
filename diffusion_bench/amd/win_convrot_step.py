"""Insert a PowerShell step into a scaffolded Windows workflow that fetches the int8 ConvRot quantizer (resolved by its
numeric GitHub id, masked, at the toolkit's pinned sha) and exports DBENCH_CONVROT_TOOL, as gen_workflow's
convrot_block does on Linux. Usage: python win_convrot_step.py WORKFLOW.yml [...]"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import ci_mask as CM

STEP = (
    "      - name: Int8 quantizer (resolved by id, masked)\n"
    "        shell: powershell\n"
    "        env:\n"
    "          GH_TOKEN: ${{ github.token }}\n"
    "        run: |\n"
    "          [Net.ServicePointManager]::SecurityProtocol = 'Tls12'\n"
    "          $h = @{}\n"
    '          if ($env:GH_TOKEN) { $h["Authorization"] = "Bearer $($env:GH_TOKEN)" }\n'
    '          $u = ""\n'
    "          for ($i = 0; $i -lt 5 -and -not $u; $i++) {\n"
    f'            try {{ $u = (Invoke-RestMethod -Headers $h -TimeoutSec 30 "https://api.github.com/repositories/{CM.CONVROT_REPO_ID}").clone_url }} catch {{ Start-Sleep 15 }}\n'
    "          }\n"
    '          if (-not $u) { Write-Output "WARN: quantizer repository did not resolve"; exit 0 }\n'
    "          $u0 = $u.TrimEnd('/') -replace '\\.git$', ''\n"
    "          $fn = ($u0 -split 'github.com/')[-1]; $o, $n = $fn -split '/', 2\n"
    "          @($u, $u0, $fn, $o, $n, $n.ToLower(), $o.ToLower()) | Where-Object { $_ -and $_.Length -ge 4 } | Select-Object -Unique | Sort-Object Length -Descending | ForEach-Object { Write-Output \"::add-mask::$_\" }\n"
    '          $ct = Join-Path $env:RUNNER_TEMP "q8tool"\n'
    "          $ErrorActionPreference = 'Continue'\n"
    "          git init -q $ct 2>&1 | Out-Null\n"
    "          git -C $ct remote add origin $u 2>&1 | Out-Null\n"
    f"          git -C $ct fetch -q --depth 1 origin {CM.CONVROT_SHA} 2>&1 | Out-Null\n"
    "          git -C $ct checkout -q --detach FETCH_HEAD 2>&1 | Out-Null\n"
    "          $head = (git -C $ct rev-parse HEAD 2>$null)\n"
    f'          $tool = Join-Path $ct "{CM.CONVROT_PATH}"\n'
    f'          if ($head -eq "{CM.CONVROT_SHA}" -and (Test-Path $tool)) {{\n'
    '            Add-Content -Path $env:GITHUB_ENV -Value "DBENCH_CONVROT_TOOL=$tool"\n'
    f'            Write-Output "int8 quantizer at {CM.CONVROT_SHA[:10]}"\n'
    '          } else { Write-Output "WARN: int8 quantizer not fetched (head $head)" }\n'
    "          exit 0\n\n")
ANCHOR = "      - name: Preamble\n"
for wf in sys.argv[1:]:
    t = open(wf, encoding="utf-8").read()
    if "Int8 quantizer (resolved by id" in t:
        print("already", wf); continue
    assert t.count(ANCHOR) == 1, wf
    t = t.replace(ANCHOR, STEP + ANCHOR)
    # media + server logs in the artifact, as the Linux route ships them (LPIPS is scored from the PNGs / MP4s)
    a = "            ${{ env.AMD_CI_WORK }}/dbench/states/*/runs/matrix_summary.json\n"
    assert t.count(a) == 1, wf
    t = t.replace(a, a + "".join("            ${{ env.AMD_CI_WORK }}/dbench/states/*/runs/**/*.%s\n" % e
                                 for e in ("png", "mp4", "log")) + "            ${{ env.AMD_CI_WORK }}/dbench/logs\n")
    open(wf, "w", encoding="utf-8").write(t)
    print("patched", wf)
