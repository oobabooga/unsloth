# gpu_mem.ps1 OUTFILE STOPFILE: every 10 s: unix seconds;dedicated;shared graphics memory of the whole chip (MiB), until STOPFILE exists
param([string]$Out, [string]$Stop)
while (-not (Test-Path $Stop)) {
  $d = 0; $s = 0
  try { foreach ($x in @(Get-CimInstance -ClassName Win32_PerfFormattedData_GPUPerformanceCounters_GPUAdapterMemory -ErrorAction Stop)) { $d += [double]$x.DedicatedUsage; $s += [double]$x.SharedUsage } } catch { $d = -1048576; $s = -1048576 }
  Add-Content -Path $Out -Value ("{0};{1:F0};{2:F0}" -f [DateTimeOffset]::UtcNow.ToUnixTimeSeconds(), ($d/1MB), ($s/1MB)) -Encoding ASCII
  Start-Sleep -Seconds 10
}
