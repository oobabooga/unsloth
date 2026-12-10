# DC-091 probe on Windows: host memory of llama-server's MoE cache on a memory-mapped ROCm load.
$ErrorActionPreference = "Continue"
$W = Join-Path $env:RUNNER_TEMP "w"; New-Item -ItemType Directory -Force -Path $W, "$W\logs" | Out-Null
$env:HF_HOME = "$W\hf"
$TAG = "b13121-mix-284758d"
"== host"; Get-CimInstance Win32_OperatingSystem | Select-Object Caption, TotalVisibleMemorySize, FreePhysicalMemory, TotalVirtualMemorySize, FreeVirtualMemory | Format-List
Get-CimInstance Win32_VideoController | Select-Object Name, DriverVersion | Format-List
$ProgressPreference = "SilentlyContinue"
Invoke-WebRequest -UseBasicParsing -Uri "https://github.com/unslothai/llama.cpp/releases/download/$TAG/app-$TAG-windows-x64-rocm-gfx1151.zip" -OutFile "$W\l.zip"
Expand-Archive -Path "$W\l.zip" -DestinationPath "$W\llama" -Force
$SRV = (Get-ChildItem -Recurse -Path "$W\llama" -Filter llama-server.exe | Select-Object -First 1).FullName
"server: $SRV"
$dev = & $SRV --list-devices 2>&1 | Out-String; $dev
python -m venv "$W\venv"; & "$W\venv\Scripts\python.exe" -m pip install -q -U huggingface_hub
& "$W\venv\Scripts\hf.exe" download unsloth/Qwen4-35B-A3B-GGUF --include "UD-IQ3_S/*" --local-dir "$W\m" | Out-Null
$M = (Get-ChildItem "$W\m\UD-IQ3_S\*00001-of-00002.gguf").FullName
Get-ChildItem "$W\m\UD-IQ3_S" | Select-Object Name, Length | Format-Table
$free = [int]([regex]::Match($dev, '(\d+) MiB free').Groups[1].Value)
$TARGET = $free - 16226 + 992
"device free $free MiB, --fit-target $TARGET"
$PROMPT = (@("The quick brown fox jumps over the lazy dog.") * 60) -join " "
function AvailMiB { [int]((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1024) }
function CommitFreeMiB { [int]((Get-CimInstance Win32_OperatingSystem).FreeVirtualMemory / 1024) }
function Run($name, $envs, $extra) {
  ""; "########## $name env=[$($envs.Keys -join ',')] args=[$($extra -join ' ')]"
  foreach ($k in $envs.Keys) { Set-Item -Path "env:$k" -Value $envs[$k] }
  $log = "$W\logs\$name.log"
  $before = AvailMiB; $cbefore = CommitFreeMiB
  $a = @("-m", "`"$M`"", "--port", "8181", "-c", "32768", "--parallel", "1", "--flash-attn", "on", "--fit", "on", "--fit-target", "$TARGET", "-ctk", "q8_0", "-ctv", "q8_0", "--no-warmup") + $extra
  $p = Start-Process -FilePath $SRV -ArgumentList $a -RedirectStandardError $log -RedirectStandardOutput "$log.out" -PassThru -NoNewWindow
  $peakPriv = 0; $peakWs = 0; $ok = $false
  for ($i = 0; $i -lt 1200; $i++) {
    if ($p.HasExited) { "DIED rc=$($p.ExitCode)"; break }
    $p.Refresh(); if ($p.PrivateMemorySize64 -gt $peakPriv) { $peakPriv = $p.PrivateMemorySize64 }; if ($p.WorkingSet64 -gt $peakWs) { $peakWs = $p.WorkingSet64 }
    try { $r = Invoke-WebRequest -UseBasicParsing -Uri "http://127.0.0.1:8181/health" -TimeoutSec 2; if ($r.StatusCode -eq 200) { $ok = $true; break } } catch {}
    Start-Sleep -Milliseconds 500
  }
  if ($ok) {
    foreach ($k in 1..2) {
      $body = @{ prompt = $PROMPT; n_predict = 128; temperature = 0 } | ConvertTo-Json
      $t = (Invoke-RestMethod -Uri "http://127.0.0.1:8181/completion" -Method Post -Body $body -ContentType "application/json").timings
      "pp {0:N1} tok/s ({1} tok), tg {2:N1} tok/s" -f $t.prompt_per_second, $t.prompt_n, $t.predicted_per_second
    }
    $p.Refresh(); if ($p.PrivateMemorySize64 -gt $peakPriv) { $peakPriv = $p.PrivateMemorySize64 }
    "RESULT {0}: private={1} MiB ws={2} MiB peak_private={3} MiB peak_ws={4} MiB avail {5}->{6} MiB commit_free {7}->{8} MiB" -f $name, [int]($p.PrivateMemorySize64/1MB), [int]($p.WorkingSet64/1MB), [int]($peakPriv/1MB), [int]($peakWs/1MB), $before, (AvailMiB), $cbefore, (CommitFreeMiB)
  }
  Select-String -Path $log, "$log.out" -Pattern "materialize_mapped|host_map|init_device_lookup|MoE cache size|moe cache auto|CPU_Mapped model buffer|ROCm0 model buffer|mlock|failed|error" | Select-Object -First 20 | ForEach-Object { $_.Line }
  if (-not $p.HasExited) { Stop-Process -Id $p.Id -Force }; Start-Sleep -Seconds 5
  foreach ($k in $envs.Keys) { Remove-Item -Path "env:$k" -ErrorAction SilentlyContinue }
}
Run "cache_mmap" @{} @("--lazy-mode", "off", "--moe-cache-mib", "auto")
Run "cache_mmap_nomat" @{ LLAMA_MOE_CACHE_MATERIALIZE = "0" } @("--lazy-mode", "off", "--moe-cache-mib", "auto")
Run "nocache_mmap" @{} @("--lazy-mode", "off")
Run "cache_mlock" @{} @("--lazy-mode", "off", "--load-mode", "mmap+mlock", "--moe-cache-mib", "auto")
"done"
exit 0
