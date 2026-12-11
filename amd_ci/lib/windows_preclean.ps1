# Stop processes left by a cancelled earlier run before the venv is (re)built: they hold the venv's
# python.exe, its DLLs (MIOpen.dll: WinError 5 on the reinstall) or gloo ports.
#
# Owned = the process's executable lies INSIDE this job's work dir ($env:AMD_CI_WORK) or the runner's
# temp dir, by a real directory boundary (`...\_temp\` never matches `...\_temp-other\`). This process
# and its ancestors are never stopped. Waits after stopping so setup does not race the exits.
#
#   & "$env:GITHUB_WORKSPACE\amd_ci\lib\windows_preclean.ps1"                  (before setup)
#   & "$env:GITHUB_WORKSPACE\amd_ci\lib\windows_preclean.ps1" -CurrentJobOnly  (teardown: this job's dir only,
#                                                                                which must lie inside RUNNER_TEMP)
param([switch]$CurrentJobOnly)
$ErrorActionPreference = "Continue"
$cmp = [StringComparison]::OrdinalIgnoreCase
# Startup: RUNNER_TEMP, plus AMD_CI_WORK only when it lies inside RUNNER_TEMP. An AMD_CI_WORK from outside
# (a stale export, a mistyped path) must never widen what is stopped beyond the runner's own temp tree.
$roots = @()
if ($env:RUNNER_TEMP -and (Test-Path -LiteralPath $env:RUNNER_TEMP -PathType Container)) {
    $t0 = (Resolve-Path -LiteralPath $env:RUNNER_TEMP).ProviderPath.TrimEnd('\', '/')
    if ($t0.Length -gt 3) {
        $roots += $t0
        if ($env:AMD_CI_WORK -and (Test-Path -LiteralPath $env:AMD_CI_WORK -PathType Container)) {
            $w0 = (Resolve-Path -LiteralPath $env:AMD_CI_WORK).ProviderPath.TrimEnd('\', '/')
            if ($w0.StartsWith($t0 + '\', $cmp)) { $roots += $w0 }
            else { Write-Host "preclean: AMD_CI_WORK is not inside RUNNER_TEMP; ignoring it" }
        }
    }
}
if ($CurrentJobOnly) {
    if (-not $env:AMD_CI_WORK -or -not $env:RUNNER_TEMP -or
        -not (Test-Path -LiteralPath $env:AMD_CI_WORK -PathType Container) -or
        -not (Test-Path -LiteralPath $env:RUNNER_TEMP -PathType Container)) { Write-Host "preclean: no job work dir"; return }
    $w = (Resolve-Path -LiteralPath $env:AMD_CI_WORK).ProviderPath.TrimEnd('\', '/')
    $t = (Resolve-Path -LiteralPath $env:RUNNER_TEMP).ProviderPath.TrimEnd('\', '/')
    if ($t.Length -le 3 -or -not $w.StartsWith($t + '\', $cmp)) { Write-Host "preclean: AMD_CI_WORK is not inside RUNNER_TEMP"; return }
    $roots = @($w)
}
$prefixes = @()
foreach ($r in $roots) {
    if ($r -and (Test-Path -LiteralPath $r -PathType Container)) {
        $full = (Resolve-Path -LiteralPath $r).ProviderPath.TrimEnd('\', '/')
        # A drive root or a near-empty path would match the whole box.
        if ($full.Length -gt 3) { $prefixes += ($full + '\') }
    }
}
if ($prefixes.Count -eq 0) { Write-Host "preclean: no work root to clean"; return }
$protected = @{}
$cur = $PID
while ($cur -and -not $protected.ContainsKey([int]$cur)) {
    $protected[[int]$cur] = $true
    $proc = Get-CimInstance Win32_Process -Filter "ProcessId = $cur" -ErrorAction SilentlyContinue
    $cur = if ($proc) { $proc.ParentProcessId } else { $null }
}
$orphans = @(Get-Process -ErrorAction SilentlyContinue | Where-Object {
    $p = $_.Path
    -not $protected.ContainsKey($_.Id) -and $p -and
        @($prefixes | Where-Object { $p.StartsWith($_, $cmp) }).Count -gt 0
})
$orphans | ForEach-Object { Write-Host "stopping orphan $($_.Id) $($_.Path) started $($_.StartTime)" }
$orphans | Stop-Process -Force -ErrorAction SilentlyContinue
Write-Host "orphans stopped: $($orphans.Count)"
if ($orphans.Count -gt 0) { Start-Sleep -Seconds 3 }
