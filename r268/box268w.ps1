# box268w.ps1 (row 268 pin prep, Windows 11 leg): GGML_CPU_FA_QUERY_TILES on the AMD CI Windows runner, CPU only.
# P = upstream b13559 source (sha checked), X = P + 51-fa-query-tiles.patch (ops.cpp + test sha checked; X == pin-cpu-fa-query-tiles-b13559).
# 1. Ship-like build of P and X: clang 22.1.8 via cmake/x64-windows-llvm.cmake, Ninja, GGML_NATIVE=OFF, BACKEND_DL, CPU_ALL_VARIANTS,
#    OpenMP (the unsloth-prebuilt-cpu.yml Windows x64 recipe minus BoringSSL / RPC).
# 2. Unit gate (test-cpu-fa-query-tiles, 18 shapes, byte equal across unset / 0 / trace / 1) built twice: clang and MSVC cl.exe,
#    GGML_NATIVE=ON, BACKEND_DL=OFF.
# 3. Teacher-forced exactness: llama-perplexity --kl-divergence-base sha for P / OFF / ON / TRACE (gemma-4-26B, c 4096, ub 64, t 8).
# 4. Server A/B (run268w.py gemma t8): follow-up 4032+64 (engaged) and 4032+96 (bypass), 960+64, passkey + 128 greedy;
#    ids + top-20 logprobs compared by summ268.py. No token or secret on the runner; public models, sha256 checked.
$ErrorActionPreference = "Continue"
$W = "$env:AMD_CI_WORK\w"; $K = "$env:GITHUB_WORKSPACE\r268"; $O = "$W\out"; $M = "$W\m"
New-Item -ItemType Directory -Force -Path $O, $M | Out-Null
function Log($s) { $l = "[$(Get-Date -Format HH:mm:ss)] $s"; Write-Host $l; Add-Content -Encoding utf8 -Path "$O\box.log" -Value $l }
function Die($s, $rc) { Log "FAILED: $s"; exit $rc }
function ShaOk($want, $f) { $h = (Get-FileHash -Algorithm SHA256 -LiteralPath $f).Hash.ToLower(); if ($h -ne $want) { Die "sha $f = $h, want $want" 2 }; Log "sha ok $f" }
$t00 = Get-Date
Log "RUNNER_NAME='$env:RUNNER_NAME' W=$W"
$cpu = (Get-CimInstance Win32_Processor | Select-Object -First 1)
Log "cpu $($cpu.Name) cores $($cpu.NumberOfCores) threads $($cpu.NumberOfLogicalProcessors); RAM $([int]((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory/1GB)) GiB; $((Get-CimInstance Win32_OperatingSystem).Caption) $((Get-CimInstance Win32_OperatingSystem).Version)"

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
Log "vcvars $vc exists=$(Test-Path $vc)"
if (-not (Test-Path $vc)) { Die "no Visual Studio vcvars64.bat" 1 }
cmd /c "`"$vc`" >nul 2>&1 && set" | ForEach-Object { if ($_ -match '^([^=]+)=(.*)$') { [Environment]::SetEnvironmentVariable($matches[1], $matches[2]) } }
Log "cl: $((cmd /c 'cl 2>&1') | Select-Object -First 1)"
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
Log "libomp files in the LLVM tree: $($omp -join ', ')"

# ---- sources
$SRC = "$K\src_b13559.tar.xz"
ShaOk "a3a10271617efaccd8fdfd544a2d74483781be43ade30dd02240c6e0a1241803" $SRC
ShaOk "888f11eb6c127fe71cb6872083b5b0ec1cc80b8925dbfe5ca7e9b5090d1aed0f" "$K\51-fa-query-tiles.patch"
foreach ($t in "p", "x") { New-Item -ItemType Directory -Force -Path "$W\s$t" | Out-Null; tar.exe -xJf $SRC -C "$W\s$t" --strip-components=1 }
ShaOk "32189d9b1242cc2dd504a983cedcf8845ec1567526062ded2ff61e88f439b7a8" "$W\sp\ggml\src\ggml-cpu\ops.cpp"
Push-Location "$W\sx"; git.exe -c core.autocrlf=false -c core.eol=lf apply --whitespace=nowarn "$K\51-fa-query-tiles.patch"; $arc = $LASTEXITCODE; Pop-Location
if ($arc -ne 0) { Die "patch apply" 2 }
ShaOk "9b1d0e970b59bf7ed485854f5b73835c283e727cf832af7911809201edc3f529" "$W\sx\ggml\src\ggml-cpu\ops.cpp"
ShaOk "08d3718cf8428ef3d5950e799f75972b87b4764cc12e3483a83c58b99bde7813" "$W\sx\tests\test-cpu-fa-query-tiles.cpp"

# ---- 1. ship-like clang builds of P and X
foreach ($t in "p", "x") {
  $B = "$W\b$t"
  cmake -S "$W\s$t" -B $B -G Ninja "-DCMAKE_MAKE_PROGRAM=$NINJA" -DCMAKE_BUILD_TYPE=Release "-DCMAKE_TOOLCHAIN_FILE=$W\s$t\cmake\x64-windows-llvm.cmake" `
    -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_BUILD_BORINGSSL=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_CURL=OFF `
    -DGGML_NATIVE=OFF -DGGML_BACKEND_DL=ON -DGGML_CPU_ALL_VARIANTS=ON -DGGML_OPENMP=ON -DGGML_RPC=OFF `
    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_SERVER=ON *> "$O\cmake_$t.log"
  if ($LASTEXITCODE -ne 0) { Get-Content "$O\cmake_$t.log" -Tail 30 | ForEach-Object { Log "  $_" }; Die "configure $t" 2 }
  Get-Content "$O\cmake_$t.log" | Select-String -Pattern "compiler identification|OpenMP|GGML_CPU_ALL_VARIANTS|Adding CPU backend variant" | ForEach-Object { Log "  ${t}: $_" }
  $tb = Get-Date
  cmake --build $B -j 16 *> "$O\build_$t.log"
  $brc = $LASTEXITCODE
  Log "build $t rc=$brc $([int]((Get-Date) - $tb).TotalSeconds) s"
  if ($brc -ne 0) { Get-Content "$O\build_$t.log" | Select-String -Pattern "error|FAILED" | Select-Object -First 30 | ForEach-Object { Log "  $_" }; Die "build $t" 2 }
  foreach ($f in $omp) { if ($f -like "*.dll") { Copy-Item "$LLVM\bin\$f" "$B\bin\" -ErrorAction SilentlyContinue } }
  Log "  $t bin: $((Get-ChildItem "$B\bin" -Filter 'ggml-cpu-*.dll' | ForEach-Object { $_.Name }) -join ' ')"
}

# ---- 2. unit gate, clang and MSVC
$unitrc = 0
foreach ($cc in "clang", "msvc") {
  $B = "$W\bu_$cc"
  $tc = if ($cc -eq "clang") { "-DCMAKE_TOOLCHAIN_FILE=$W\sx\cmake\x64-windows-llvm.cmake" } else { "-DCMAKE_C_COMPILER=cl" }
  $tcx = if ($cc -eq "clang") { "-DCMAKE_BUILD_TYPE=Release" } else { "-DCMAKE_CXX_COMPILER=cl" }
  cmake -S "$W\sx" -B $B -G Ninja "-DCMAKE_MAKE_PROGRAM=$NINJA" -DCMAKE_BUILD_TYPE=Release $tc $tcx -DGGML_NATIVE=ON -DGGML_BACKEND_DL=OFF -DBUILD_SHARED_LIBS=ON `
    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF `
    -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_UI=OFF *> "$O\cmake_u_$cc.log"
  Get-Content "$O\cmake_u_$cc.log" | Select-String -Pattern "compiler identification|OpenMP|x86 detected|Adding CPU backend" | ForEach-Object { Log "  u_${cc}: $_" }
  cmake --build $B -j 16 --target ggml ggml-base ggml-cpu *> "$O\build_u_$cc.log"
  Log "unit lib build $cc rc=$LASTEXITCODE"
  $libs = @("ggml.lib", "ggml-base.lib", "ggml-cpu.lib") | ForEach-Object { (Get-ChildItem -Path $B -Recurse -Filter $_ | Select-Object -First 1).FullName }
  Log "  import libs: $($libs -join ' ')"
  $exe = "$B\bin\test-cpu-fa-query-tiles.exe"
  if ($cc -eq "clang") {
    & "$LLVM\bin\clang++.exe" -O2 -std=c++17 -I"$W\sx\ggml\include" "$W\sx\tests\test-cpu-fa-query-tiles.cpp" -o $exe @libs *> "$O\unit_compile_$cc.log"
  } else {
    Push-Location "$B\bin"; cl.exe /nologo /O2 /std:c++17 /EHsc /I"$W\sx\ggml\include" "$W\sx\tests\test-cpu-fa-query-tiles.cpp" /Fe:$exe /link @libs *> "$O\unit_compile_$cc.log"; Pop-Location
  }
  Log "unit compile $cc rc=$LASTEXITCODE exe=$(Test-Path $exe)"
  if (-not (Test-Path $exe)) { Get-Content "$O\unit_compile_$cc.log" -Tail 20 | ForEach-Object { Log "  $_" }; $unitrc = 4; continue }
  foreach ($f in $omp) { if ($f -like "*.dll") { Copy-Item "$LLVM\bin\$f" "$B\bin\" -ErrorAction SilentlyContinue } }
  & $PYV -I "$K\unit268.py" $exe "$O\unit_$cc" *> "$O\unit_$cc.log"
  $urc = $LASTEXITCODE
  Log "unit $cc rc=$urc : $(Get-Content "$O\unit_$cc.log" -Tail 1)"
  if ($urc -ne 0) { Get-Content "$O\unit_$cc.log" | Select-Object -First 25 | ForEach-Object { Log "  $_" }; $unitrc = 4 }
}
if ($unitrc -ne 0) { Log "unit gate FAILED on at least one compiler; continuing so the timing cell still reports" }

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

# ---- 4. teacher-forced exactness
New-Item -ItemType Directory -Force -Path "$O\gemma\ppl" | Out-Null
foreach ($arm in "P", "OFF", "ON", "TRACE") {
  $B = if ($arm -eq "P") { "$W\bp\bin" } else { "$W\bx\bin" }
  Remove-Item Env:GGML_CPU_FA_QUERY_TILES -ErrorAction SilentlyContinue
  if ($arm -eq "ON") { $env:GGML_CPU_FA_QUERY_TILES = "1" } elseif ($arm -eq "TRACE") { $env:GGML_CPU_FA_QUERY_TILES = "trace" }
  & "$B\llama-perplexity.exe" -m $GM -f "$M\wiki.test.raw" -c 4096 --chunks 1 -b 64 -ub 64 -t 8 -fa on --verbosity 4 --kl-divergence-base "$O\gemma\ppl\$arm.kld" *> "$O\gemma\ppl\$arm.log"
  $prc = $LASTEXITCODE
  $h = if (Test-Path "$O\gemma\ppl\$arm.kld") { (Get-FileHash -Algorithm SHA256 "$O\gemma\ppl\$arm.kld").Hash.ToLower() } else { "missing" }
  Set-Content -Path "$O\gemma\ppl\$arm.sha256" -Value $h
  Remove-Item -Force "$O\gemma\ppl\$arm.kld" -ErrorAction SilentlyContinue
  $fe = (Select-String -Path "$O\gemma\ppl\$arm.log" -Pattern "Final estimate.*" | Select-Object -First 1).Matches.Value
  $tl = @(Select-String -Path "$O\gemma\ppl\$arm.log" -Pattern "GGML_CPU_FA_QUERY_TILES Q=").Count
  $var = (Select-String -Path "$O\gemma\ppl\$arm.log" -Pattern "ggml-cpu-[a-z0-9]+\.dll|CPU backend|load_backend" | Select-Object -First 2 | ForEach-Object { $_.Line }) -join " | "
  Log "ppl $arm rc=$prc $fe sha $($h.Substring(0, [Math]::Min(12, $h.Length))) tiles $tl ; $var"
}
Remove-Item Env:GGML_CPU_FA_QUERY_TILES -ErrorAction SilentlyContinue
Copy-Item -Recurse "$O\unit_clang" "$O\gemma\unit" -ErrorAction SilentlyContinue

# ---- 5. server A/B (Gemma t8, cached 4032+64 / +96, 960+64, passkey + greedy)
& $PYV -I -u "$K\run268w.py" gemma "$W\bp\bin" "$W\bx\bin" "$O\gemma" --model $GM --draft $GD --text "$M\wiki.test.raw" `
  --threads 8 --rounds $env:R268_ROUNDS --reps 3 --lengths "64,96" --no-cold --port 18744 *>> "$O\run268w.log"
Log "run268w rc=$LASTEXITCODE"
Get-Content "$O\run268w.log" -Tail 5 | ForEach-Object { Log "  $_" }
& $PYV -I "$K\summ268.py" "$O\gemma" *> "$O\summary.txt"
Get-Content "$O\summary.txt" | ForEach-Object { Log "  $_" }
Log "=== box268w done rc_unit=$unitrc total $([int]((Get-Date) - $t00).TotalSeconds) s ==="
exit $unitrc
