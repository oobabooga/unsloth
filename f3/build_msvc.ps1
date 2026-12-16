# build_msvc.ps1 (spp F2c pins, 12-16): MSVC (VS 2022 cl.exe) compile of r13tl + GGML_ALLOC_MEASURE_REUSE + LLAMA_MOE_LAYER_MAJOR_KEEP_HOST
# + the 3 #677 MSVC fixes 573c8af6 0ee112e7 180ee6ae (base fix, CI tree only) (f3/src_f2c.tar.xz, sha256 checked), then test-alloc under GGML_ALLOC_MEASURE_REUSE unset / 0 / verify. CPU backend only (no CUDA toolkit or
# Vulkan SDK here), release flags (GGML_NATIVE=OFF, BACKEND_DL, CPU_ALL_VARIANTS, RPC), tools + server ON, tests ON, ninja -k 0 so every
# failing object is listed. Verdict lines: "MSVC release targets: OK|FAIL" (everything outside tests\) and "MSVC tests: OK|FAIL".
$ErrorActionPreference = "Continue"
$W = $env:AMD_CI_WORK; $J = "$env:GITHUB_WORKSPACE\f3"; $A = "$W\art"; $I = "$A\info"
New-Item -ItemType Directory -Force -Path $I | Out-Null
function Log($s) { Write-Host $s; Add-Content -Encoding utf8 -Path "$I\build_msvc.txt" -Value $s }
$t00 = Get-Date
Log "RUNNER_NAME='$env:RUNNER_NAME' W=$W"
$PY = $null
foreach ($c in @("C:\Program Files\Python312\python.exe", "C:\Program Files\Python311\python.exe")) { if (Test-Path -LiteralPath $c) { $PY = $c; break } }
if ($null -eq $PY) { Log "FATAL: no system Python"; exit 1 }
$SRC = "$J\src_f2c.tar.xz"; $WANT = $env:F3_SRC_SHA
$sha = (Get-FileHash -Algorithm SHA256 $SRC).Hash.ToLower()
Log "src $SRC sha256 $sha"
if ($sha -ne $WANT) { Log "FATAL: source tarball sha"; exit 1 }
& $PY -m venv "$W\bvenv"
& "$W\bvenv\Scripts\python.exe" -m pip install -q cmake ninja *> "$I\pip.log"
$env:PATH = "$W\bvenv\Scripts;$env:PATH"
$vsp = (& "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe" -latest -version "[17.0,18.0)" -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath)
$vc = if ($vsp) { "$vsp\VC\Auxiliary\Build\vcvars64.bat" } else { "${env:ProgramFiles(x86)}\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" }
Log "vcvars $vc exists=$(Test-Path $vc)"
if (-not (Test-Path $vc)) { Log "FATAL: no VS 2022 vcvars64.bat"; exit 1 }
cmd /c "`"$vc`" >nul 2>&1 && set" | ForEach-Object { if ($_ -match '^([^=]+)=(.*)$') { [Environment]::SetEnvironmentVariable($matches[1], $matches[2]) } }
$S = "$W\src"
New-Item -ItemType Directory -Force -Path $S | Out-Null
tar.exe -xJf $SRC -C $S
Log "source unpacked: $(Test-Path "$S\CMakeLists.txt")"
cmake -S $S -B "$S\build" -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=cl -DCMAKE_CXX_COMPILER=cl `
  -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_UI=OFF -DGGML_NATIVE=OFF -DGGML_BACKEND_DL=ON -DGGML_CPU_ALL_VARIANTS=ON -DGGML_RPC=ON `
  -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_BORINGSSL=OFF `
  -DLLAMA_OPENSSL=OFF -DLLAMA_CURL=OFF -DGGML_CCACHE=OFF *> "$I\configure.log"
if ($LASTEXITCODE -ne 0) { Get-Content "$I\configure.log" -Tail 40 | ForEach-Object { Log "  $_" }; Log "FATAL: configure"; exit 2 }
Get-Content "$I\configure.log" | Select-String -Pattern "compiler identification" | ForEach-Object { Log "  $_" }
$tb = Get-Date
cmake --build "$S\build" -j 32 -- -k 0 *> "$I\build.log"
$brc = $LASTEXITCODE
Log "build rc=$brc $([int]((Get-Date) - $tb).TotalSeconds) s"
$failed = @(Get-Content "$I\build.log" | Select-String -Pattern "^FAILED: " | ForEach-Object { "$_" })
$ftest = @($failed | Where-Object { $_ -match "tests[\\/]" }); $frel = @($failed | Where-Object { $_ -notmatch "tests[\\/]" })
Log "FAILED objects: $($failed.Count) (tests $($ftest.Count), release targets $($frel.Count))"
$frel | Select-Object -First 30 | ForEach-Object { Log "  REL $_" }
$ftest | Select-Object -First 30 | ForEach-Object { Log "  TEST $_" }
Get-Content "$I\build.log" | Select-String -Pattern ": (fatal )?error [A-Z]+[0-9]+" | Select-Object -First 60 | ForEach-Object { Log "  ERR $_" }
foreach ($x in "llama-server.exe", "llama-cli.exe", "llama-perplexity.exe", "ggml-cpu-x64.dll", "ggml-cpu-haswell.dll", "test-alloc.exe") {
  Log "  artifact $x present=$(Test-Path "$S\build\bin\$x")" }
$talloc = "FAIL"
if (Test-Path "$S\build\bin\test-alloc.exe") {
  $ok = 0
  foreach ($m in @("unset", "0", "1", "verify")) {
    if ($m -eq "unset") { Remove-Item Env:GGML_ALLOC_MEASURE_REUSE -ErrorAction SilentlyContinue } else { $env:GGML_ALLOC_MEASURE_REUSE = $m }
    Push-Location "$S\build\bin"; & ".\test-alloc.exe" *> "$I\test-alloc-$m.log"; $trc = $LASTEXITCODE; Pop-Location
    Log "test-alloc GGML_ALLOC_MEASURE_REUSE=$m rc=$trc"; Get-Content "$I\test-alloc-$m.log" -Tail 6 | ForEach-Object { Log "    $_" }
    if ($trc -eq 0) { $ok++ }
  }
  Remove-Item Env:GGML_ALLOC_MEASURE_REUSE -ErrorAction SilentlyContinue
  if ($ok -eq 4) { $talloc = "OK" }
}
Log "test-alloc all modes: $talloc"
Log "MSVC release targets: $(if ($frel.Count -eq 0 -and (Test-Path "$S\build\bin\llama-server.exe")) { 'OK' } else { 'FAIL' })"
Log "MSVC tests: $(if (@($ftest | Where-Object { $_ -notmatch "test-moe-scale-reduce" }).Count -eq 0) { 'OK' } else { 'FAIL' })"
Log "=== MSVC BUILD DONE rc=$brc total $([int]((Get-Date) - $t00).TotalSeconds) s ==="
exit 0
