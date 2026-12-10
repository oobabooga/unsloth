# DC-091 A/B on Windows: Studio's reporter plan (main) vs the fix (LLAMA_MOE_CACHE_MATERIALIZE=0).
# The 6900 XT log's expert placement is forced (-ot exps=CPU, --moe-cache-mib 6858).
$ErrorActionPreference = "Continue"
$ProgressPreference = "SilentlyContinue"
$W = Join-Path $env:RUNNER_TEMP "w"; New-Item -ItemType Directory -Force -Path $W, "$W\logs" | Out-Null
$env:HF_HOME = "$W\hf"
$TAG = "b13121-mix-284758d"
Get-CimInstance Win32_OperatingSystem | Select-Object TotalVisibleMemorySize, FreePhysicalMemory, TotalVirtualMemorySize | Format-List
Invoke-WebRequest -UseBasicParsing -Uri "https://github.com/unslothai/llama.cpp/releases/download/$TAG/app-$TAG-windows-x64-rocm-gfx1151.zip" -OutFile "$W\l.zip"
Expand-Archive -Path "$W\l.zip" -DestinationPath "$W\llama" -Force
$SRV = (Get-ChildItem -Recurse -Path "$W\llama" -Filter llama-server.exe | Select-Object -First 1).FullName
python -m venv "$W\venv"; & "$W\venv\Scripts\python.exe" -m pip install -q -U huggingface_hub
foreach ($q in "UD-IQ3_S", "UD-Q4_K_XL") { & "$W\venv\Scripts\hf.exe" download unsloth/Qwen4-35B-A3B-GGUF --include "$q/*" --local-dir "$W\m" | Out-Null }
Get-ChildItem -Recurse "$W\m" -Filter *.gguf | Select-Object Name, Length | Format-Table
$SHORT = (@("The quick brown fox jumps over the lazy dog.") * 60) -join " "
$words = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu".Split(" ")
$rng = New-Object System.Random 0
$LONG = (1..6000 | ForEach-Object { $words[$rng.Next(0, $words.Length)] }) -join " "
function AvailMiB { [int]((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1024) }
function Run($name, $quant, $envs) {
  ""; "########## $name ($quant) env=[$($envs.Keys -join ',')]"
  foreach ($k in $envs.Keys) { Set-Item -Path "env:$k" -Value $envs[$k] }
  $M = (Get-ChildItem "$W\m\$quant\*00001-of-00002.gguf").FullName
  $log = "$W\logs\$name.log"
  $before = AvailMiB
  $a = @("-m", "`"$M`"", "--port", "8181", "--parallel", "1", "--flash-attn", "on", "--no-context-shift", "-c", "262144", "--ubatch-size", "2048", "--cache-ram", "8192", "--jinja", "--fit", "off", "-ngl", "99", "-ot", "exps=CPU", "--moe-cache-mib", "6858", "--no-warmup")
  $p = Start-Process -FilePath $SRV -ArgumentList $a -RedirectStandardError $log -RedirectStandardOutput "$log.out" -PassThru -NoNewWindow
  $peakPriv = 0; $ok = $false
  for ($i = 0; $i -lt 1600; $i++) {
    if ($p.HasExited) { "DIED during load rc=$($p.ExitCode)"; break }
    $p.Refresh(); if ($p.PrivateMemorySize64 -gt $peakPriv) { $peakPriv = $p.PrivateMemorySize64 }
    try { $r = Invoke-WebRequest -UseBasicParsing -Uri "http://127.0.0.1:8181/health" -TimeoutSec 2; if ($r.StatusCode -eq 200) { $ok = $true; break } } catch {}
    Start-Sleep -Milliseconds 500
  }
  if ($ok) {
    $p.Refresh()
    "LOADED {0}: private={1} MiB ws={2} MiB avail {3}->{4} MiB" -f $name, [int]($p.PrivateMemorySize64/1MB), [int]($p.WorkingSet64/1MB), $before, (AvailMiB)
    foreach ($pr in @($SHORT, $LONG, $SHORT)) {
      try {
        $body = @{ prompt = $pr; n_predict = 128; temperature = 0 } | ConvertTo-Json
        $t = (Invoke-RestMethod -Uri "http://127.0.0.1:8181/completion" -Method Post -Body $body -ContentType "application/json" -TimeoutSec 1200).timings
        "pp {0:N1} tok/s ({1} tok), tg {2:N1} tok/s" -f $t.prompt_per_second, $t.prompt_n, $t.predicted_per_second
      } catch { "REQUEST FAILED: $_" }
      if (-not $p.HasExited) { $p.Refresh(); if ($p.PrivateMemorySize64 -gt $peakPriv) { $peakPriv = $p.PrivateMemorySize64 } }
    }
    if ($p.HasExited) { "RESULT {0}: SERVER DIED rc={1}" -f $name, $p.ExitCode }
    else { $p.Refresh(); "RESULT {0}: alive private={1} MiB ws={2} MiB peak_private={3} MiB avail_now={4} MiB" -f $name, [int]($p.PrivateMemorySize64/1MB), [int]($p.WorkingSet64/1MB), [int]($peakPriv/1MB), (AvailMiB) }
  }
  Select-String -Path $log, "$log.out" -Pattern "materialize_mapped|host_map|init_device_lookup|MoE cache size|CPU_Mapped model buffer|ROCm0 model buffer|lazy read|failed|error|bad_alloc" | Select-Object -First 14 | ForEach-Object { $_.Line }
  if (-not $p.HasExited) { Stop-Process -Id $p.Id -Force }; Start-Sleep -Seconds 8
  foreach ($k in $envs.Keys) { Remove-Item -Path "env:$k" -ErrorAction SilentlyContinue }
}
Run "q4_main" "UD-Q4_K_XL" @{}
Run "q4_fix" "UD-Q4_K_XL" @{ LLAMA_MOE_CACHE_MATERIALIZE = "0" }
Run "iq3_main" "UD-IQ3_S" @{}
Run "iq3_fix" "UD-IQ3_S" @{ LLAMA_MOE_CACHE_MATERIALIZE = "0" }
"done"
exit 0
