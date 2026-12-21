# box281w.ps1 (row 281, Windows 11 leg): r13 r108 GGML_CPU_FA_PACK_K8 on top of #802 (QUERY_TILES=1), AMD CI Windows runner, CPU only.
# Adapted from the row 268 Windows driver box268w.ps1.
# PARENT = r14.2 release source (sha checked) + route4 #792 + #802 (51 patch); TEST = PARENT + 108-fa-pack-k8 (ops.cpp shas checked).
# 1. Ship-like build of both: clang 22.1.8 via cmake/x64-windows-llvm.cmake, Ninja, GGML_NATIVE=OFF, BACKEND_DL, CPU_ALL_VARIANTS, OpenMP.
# 2. Unit gate on the test tree (clang, GGML_NATIVE=ON, BACKEND_DL=OFF): byte equal unset / 0 / trace / 1, trace iff predicted.
# 3. Teacher-forced exactness: llama-perplexity --kl-divergence-base sha for P / OFF / ON / TRACE (c 4096, ub 64).
# 4. Server A/B (run281.py, pinned affinity, adaptive rounds). No token or secret on the runner; public inputs, sha256 checked.
# usage: box281w.ps1 -Leg gemma|gemma16
param([string]$Leg = "gemma")
$ErrorActionPreference = "Continue"
$W = "$env:AMD_CI_WORK\w"; $K = "$env:GITHUB_WORKSPACE\r281"; $O = "$W\out"; $M = "$W\m"
New-Item -ItemType Directory -Force -Path $O, $M | Out-Null
function Log($s) { $l = "[$(Get-Date -Format HH:mm:ss)] $s"; Write-Host $l; Add-Content -Encoding utf8 -Path "$O\box.log" -Value $l }
function Die($s, $rc) { Log "FAILED: $s"; exit $rc }
function ShaOk($want, $f) { $h = (Get-FileHash -Algorithm SHA256 -LiteralPath $f).Hash.ToLower(); if ($h -ne $want) { Die "sha $f = $h, want $want" 2 }; Log "sha ok $f" }
$t00 = Get-Date
if ($Leg -eq "gemma") { $TH = 8; $PORT = 18744 } elseif ($Leg -eq "gemma16") { $TH = 16; $PORT = 18745 } else { Die "unknown leg $Leg" 2 }
$ROUNDS = if ($env:R281_ROUNDS) { $env:R281_ROUNDS } else { "5" }
$MAXR = if ($env:R281_MAX_ROUNDS) { $env:R281_MAX_ROUNDS } else { "12" }
$DEADLINE = if ($env:R281_DEADLINE_MIN) { $env:R281_DEADLINE_MIN } else { "210" }
$LENGTHS = if ($env:R281_LENGTHS) { $env:R281_LENGTHS } else { "64,63,96,128" }
Log "RUNNER_NAME='$env:RUNNER_NAME' W=$W leg=$Leg t=$TH rounds=$ROUNDS..$MAXR deadline=$DEADLINE lengths=$LENGTHS"
$cpu = (Get-CimInstance Win32_Processor | Select-Object -First 1)
Log "cpu $($cpu.Name) cores $($cpu.NumberOfCores) threads $($cpu.NumberOfLogicalProcessors); RAM $([int]((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory/1GB)) GiB; $((Get-CimInstance Win32_OperatingSystem).Caption) $((Get-CimInstance Win32_OperatingSystem).Version)"
$pp = (powercfg /getactivescheme) 2>&1 | Out-String
Log "power scheme: $($pp.Trim())"

# ---- toolchains
$PY = $null
foreach ($c in @("C:\Program Files\Python312\python.exe", "C:\Program Files\Python311\python.exe")) { if (Test-Path -LiteralPath $c) { $PY = $c; break } }
if ($null -eq $PY) { Die "no system Python" 1 }
& $PY -m venv "$W\bvenv"
& "$W\bvenv\Scripts\python.exe" -m pip install -q cmake ninja *> "$O\pip.log"
$env:PATH = "$W\bvenv\Scripts;$env:PATH"
$PYV = "$W\bvenv\Scripts\python.exe"
$NINJA = "$W\bvenv\Scripts\ninja.exe"
Log "ninja $NINJA exists=$(Test-Path $NINJA); $((cmake --version) | Select-Object -First 1)"
$vsw = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
$vsp = (& $vsw -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath)
$vc = "$vsp\VC\Auxiliary\Build\vcvars64.bat"
if (-not (Test-Path $vc)) { Die "no Visual Studio vcvars64.bat" 1 }
cmd /c "`"$vc`" >nul 2>&1 && set" | ForEach-Object { if ($_ -match '^([^=]+)=(.*)$') { [Environment]::SetEnvironmentVariable($matches[1], $matches[2]) } }
$LLVM = "$W\llvm"
$tx = "$W\llvm.tar.xz"
curl.exe -fsSL --retry 3 -o $tx "https://github.com/llvm/llvm-project/releases/download/llvmorg-22.1.8/clang+llvm-22.1.8-x86_64-pc-windows-msvc.tar.xz"
if ($LASTEXITCODE -ne 0) { Die "LLVM 22.1.8 download" 2 }
Log "llvm tarball sha256 $((Get-FileHash -Algorithm SHA256 $tx).Hash.ToLower())"
New-Item -ItemType Directory -Force -Path $LLVM | Out-Null
tar.exe -xJf $tx -C $LLVM --strip-components=1
Remove-Item -Force $tx
$env:PATH = "$LLVM\bin;$env:PATH"
Log "clang: $((& "$LLVM\bin\clang.exe" --version) | Select-Object -First 1)"
$omp = @(Get-ChildItem -Path "$LLVM\bin", "$LLVM\lib" -Filter "libomp*" -ErrorAction SilentlyContinue | ForEach-Object { $_.Name })

# ---- sources
ShaOk "5c549c5ef6d3e97f47cf5f7d1ac6dab816bfc1c211b42d45494d3900d21d57e7" "$K\108-fa-pack-k8.patch"
ShaOk "888f11eb6c127fe71cb6872083b5b0ec1cc80b8925dbfe5ca7e9b5090d1aed0f" "$K\51-fa-query-tiles.patch"
ShaOk "3e65bab8c6a1f478ba3e71c6f2abd66e86645656ba920fea1f33f21b84e415fe" "$K\792-route4-a8250efab849.patch"
$SRC = "$W\src.tgz"
curl.exe -fsSL --retry 3 -o $SRC "https://github.com/unslothai/llama.cpp/releases/download/b13171-mix-036ab38/llama.cpp-source-b13171-mix-036ab38.tar.gz"
if ($LASTEXITCODE -ne 0) { Die "source download" 2 }
ShaOk "06ed75bbe9674302970743d8bc8f1d4e5c45271eff6e7c76603c2544407447a2" $SRC
foreach ($t in "p", "t") { New-Item -ItemType Directory -Force -Path "$W\s$t" | Out-Null; tar.exe -xzf $SRC -C "$W\s$t" --strip-components=1 }
ShaOk "f0267a0667bc2fefc7c61a3c19279c52f7f4f83929b0d18f8b7f6ff361119bd8" "$W\sp\ggml\src\ggml-cpu\ops.cpp"
foreach ($t in "p", "t") {
  $plist = @("792-route4-a8250efab849.patch", "51-fa-query-tiles.patch")
  if ($t -eq "t") { $plist += "108-fa-pack-k8.patch" }
  Push-Location "$W\s$t"
  foreach ($pf in $plist) {
    git.exe -c core.autocrlf=false -c core.eol=lf apply --whitespace=nowarn "$K\$pf"
    if ($LASTEXITCODE -ne 0) { Pop-Location; Die "patch apply $t $pf" 2 }
  }
  Pop-Location
}
ShaOk "4e6d201dd129170b88a9e82066ac28d14615b4219aacd93a7d4efb699c28a747" "$W\sp\ggml\src\ggml-cpu\repack.cpp"
ShaOk "0109eceb79a366b84d7b54c27692116fbc6c4455ab66e3bc0892161dcc09b2e7" "$W\sp\ggml\src\ggml-cpu\ops.cpp"
ShaOk "9e3087269ae8fbe80e6bed788e20d14856836ed226913bb5f374c295d2b0fdf5" "$W\st\ggml\src\ggml-cpu\ops.cpp"

# ---- 1. ship-like clang builds of P and T
foreach ($t in "p", "t") {
  $B = "$W\b$t"
  cmake -S "$W\s$t" -B $B -G Ninja "-DCMAKE_MAKE_PROGRAM=$NINJA" -DCMAKE_BUILD_TYPE=Release "-DCMAKE_TOOLCHAIN_FILE=$W\s$t\cmake\x64-windows-llvm.cmake" `
    -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_BUILD_BORINGSSL=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_CURL=OFF `
    -DGGML_NATIVE=OFF -DGGML_BACKEND_DL=ON -DGGML_CPU_ALL_VARIANTS=ON -DGGML_OPENMP=ON -DGGML_RPC=OFF `
    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_SERVER=ON *> "$O\cmake_$t.log"
  if ($LASTEXITCODE -ne 0) { Get-Content "$O\cmake_$t.log" -Tail 30 | ForEach-Object { Log "  $_" }; Die "configure $t" 2 }
  Get-Content "$O\cmake_$t.log" | Select-String -Pattern "compiler identification|OpenMP" | ForEach-Object { Log "  ${t}: $_" }
  $tb = Get-Date
  cmake --build $B -j 16 *> "$O\build_$t.log"
  $brc = $LASTEXITCODE
  Log "build $t rc=$brc $([int]((Get-Date) - $tb).TotalSeconds) s"
  if ($brc -ne 0) { Get-Content "$O\build_$t.log" | Select-String -Pattern "error|FAILED" | Select-Object -First 30 | ForEach-Object { Log "  $_" }; Die "build $t" 2 }
  foreach ($f in $omp) { if ($f -like "*.dll") { Copy-Item "$LLVM\bin\$f" "$B\bin\" -ErrorAction SilentlyContinue } }
  Log "  $t bin: $((Get-ChildItem "$B\bin" -Filter 'ggml-cpu-*.dll' | ForEach-Object { $_.Name }) -join ' ')"
}

# ---- 2. unit gate (clang, native) on the test tree
$unitrc = 0
$B = "$W\bu"
cmake -S "$W\st" -B $B -G Ninja "-DCMAKE_MAKE_PROGRAM=$NINJA" -DCMAKE_BUILD_TYPE=Release "-DCMAKE_TOOLCHAIN_FILE=$W\st\cmake\x64-windows-llvm.cmake" -DGGML_NATIVE=ON -DGGML_BACKEND_DL=OFF -DBUILD_SHARED_LIBS=ON `
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF `
  -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_UI=OFF *> "$O\cmake_u.log"
cmake --build $B -j 16 --target ggml ggml-base ggml-cpu *> "$O\build_u.log"
Log "unit lib build rc=$LASTEXITCODE"
$libs = @("ggml.lib", "ggml-base.lib", "ggml-cpu.lib") | ForEach-Object { (Get-ChildItem -Path $B -Recurse -Filter $_ | Select-Object -First 1).FullName }
$exe = "$B\bin\test-cpu-fa-pack-k8.exe"
& "$LLVM\bin\clang++.exe" -O2 -std=c++17 -DFA_TEST_ROWS -I"$W\st\ggml\include" "$K\test-cpu-fa-pack-k8.cpp" -o $exe @libs *> "$O\unit_compile.log"
Log "unit compile rc=$LASTEXITCODE exe=$(Test-Path $exe)"
if (-not (Test-Path $exe)) { Get-Content "$O\unit_compile.log" -Tail 20 | ForEach-Object { Log "  $_" }; $unitrc = 4 }
else {
  foreach ($f in $omp) { if ($f -like "*.dll") { Copy-Item "$LLVM\bin\$f" "$B\bin\" -ErrorAction SilentlyContinue } }
  & $PYV -I "$K\unit281.py" $exe "$O\unit" *> "$O\unit.log"
  $urc = $LASTEXITCODE
  Log "unit rc=$urc : $(Get-Content "$O\unit.log" -Tail 1)"
  if ($urc -ne 0) { Get-Content "$O\unit.log" | Select-Object -First 25 | ForEach-Object { Log "  $_" }; $unitrc = 4 }
}
if ($unitrc -ne 0) { Log "unit gate FAILED; continuing so exactness and timing still report" }

# ---- 3. models + wikitext
function HfGet($repo, $file, $sha) {
  $dst = "$M\$file"
  if (-not (Test-Path $dst)) { curl.exe -fsSL --retry 5 -o $dst "https://huggingface.co/$repo/resolve/main/$file"; if ($LASTEXITCODE -ne 0) { Die "download $repo/$file" 2 } }
  ShaOk $sha $dst
}
$td = Get-Date
HfGet "unsloth/gemma-4-26B-A4B-it-GGUF" "gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf" "ef728c8e0c337fd1067b947af006e38a9ef2419e56feced4fd29b4bf0636e30c"
HfGet "unsloth/gemma-4-26B-A4B-it-GGUF" "mtp-gemma-4-26B-A4B-it.gguf" "6326fb9f5e487aa8dcdd313a091e3c67724cb2a666ec3b7d2895b5b26d93ed1b"
curl.exe -fsSL --retry 3 -o "$M\wt.zip" "https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip"
& $PYV -I -c "import zipfile,sys; z=zipfile.ZipFile(sys.argv[1]); open(sys.argv[2],'wb').write(z.read('wikitext-2-raw/wiki.test.raw'))" "$M\wt.zip" "$M\wiki.test.raw"
if (-not (Test-Path "$M\wiki.test.raw")) { Die "wikitext" 2 }
Log "downloads done $([int]((Get-Date) - $td).TotalSeconds) s"
$GM = "$M\gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf"; $GD = "$M\mtp-gemma-4-26B-A4B-it.gguf"

# ---- 4. teacher-forced exactness (QUERY_TILES=1 and route4 in every arm)
$L = "$O\$Leg"
New-Item -ItemType Directory -Force -Path "$L\ppl" | Out-Null
$env:GGML_CPU_Q4K_ROUTE4 = "1"; $env:GGML_CPU_FA_QUERY_TILES = "1"
foreach ($arm in "P", "OFF", "ON", "TRACE") {
  $B = if ($arm -eq "P") { "$W\bp\bin" } else { "$W\bt\bin" }
  Remove-Item Env:GGML_CPU_FA_PACK_K8 -ErrorAction SilentlyContinue
  if ($arm -eq "ON") { $env:GGML_CPU_FA_PACK_K8 = "1" } elseif ($arm -eq "TRACE") { $env:GGML_CPU_FA_PACK_K8 = "trace" }
  & "$B\llama-perplexity.exe" -m $GM -f "$M\wiki.test.raw" -c 4096 --chunks 1 -b 64 -ub 64 -t $TH -fa on --verbosity 4 --kl-divergence-base "$L\ppl\$arm.kld" *> "$L\ppl\$arm.log"
  $prc = $LASTEXITCODE
  $h = if (Test-Path "$L\ppl\$arm.kld") { (Get-FileHash -Algorithm SHA256 "$L\ppl\$arm.kld").Hash.ToLower() } else { "missing" }
  Set-Content -Path "$L\ppl\$arm.sha256" -Value $h
  Remove-Item -Force "$L\ppl\$arm.kld" -ErrorAction SilentlyContinue
  $fe = (Select-String -Path "$L\ppl\$arm.log" -Pattern "Final estimate.*" | Select-Object -First 1).Matches.Value
  $pk = @(Select-String -Path "$L\ppl\$arm.log" -Pattern "GGML_CPU_FA_PACK_K8 D=").Count
  $r4 = @(Select-String -Path "$L\ppl\$arm.log" -Pattern "ROUTE4=1\) engaged").Count
  $var = (Select-String -Path "$L\ppl\$arm.log" -Pattern "load_backend: loaded CPU backend" | Select-Object -First 1 | ForEach-Object { $_.Line })
  Log "ppl $arm rc=$prc $fe sha $($h.Substring(0, [Math]::Min(12, $h.Length))) pack $pk route4 $r4 ; $var"
}
Remove-Item Env:GGML_CPU_FA_PACK_K8 -ErrorAction SilentlyContinue
Copy-Item -Recurse "$O\unit" "$L\unit" -ErrorAction SilentlyContinue

# ---- 5. server A/B
& $PYV -I -u "$K\run281.py" gemma "$W\bp\bin" "$W\bt\bin" $L --model $GM --draft $GD --text "$M\wiki.test.raw" `
  --threads $TH --rounds $ROUNDS --max-rounds $MAXR --band-target 2.0 --deadline-min $DEADLINE --reps 3 --lengths $LENGTHS --no-cold --pin auto --port $PORT *>> "$O\run281.log"
Log "run281 rc=$LASTEXITCODE"
Get-Content "$O\run281.log" -Tail 8 | ForEach-Object { Log "  $_" }
& $PYV -I "$K\summ281.py" $L *> "$O\summary.txt"
Get-Content "$O\summary.txt" | ForEach-Object { Log "  $_" }
Log "=== box281w done rc_unit=$unitrc total $([int]((Get-Date) - $t00).TotalSeconds) s ==="
exit $unitrc
