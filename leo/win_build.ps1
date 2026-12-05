# win_build.ps1: Windows 11 gfx1151 HIP builds of base (ggml-org b12969 74e7f446 + leo\base_vs_b12969.patch = pin set e7d43a4b070) and each head
# (base + leo\<v>_vs_base.patch), incrementally in one tree / build dir, same flags. Toolchain = the k15 / k19 recipe: TheRock dist tarball
# 10.2.0a20261017 (clang + HIP runtime), VS 2022 vcvars, Ninja; Release, shared libs, tests on; TheRock DLLs + rocblas / hipblaslt kernels
# (kpack step) beside the exes. Every applied tree is checked against leo\TREES. Bins -> $env:AMD_CI_WORK\bins\<name>.
$ErrorActionPreference = "Continue"
$VARIANTS = if ($env:LEO_VARIANTS) { $env:LEO_VARIANTS -split " " } else { @("p345", "pall", "p321") }
$W = $env:AMD_CI_WORK; $OUT = "$W\out"; $L = "$env:GITHUB_WORKSPACE\leo"; $S = "$W\src"; $B = "$W\build"
$TARGETS = @("llama-server", "llama-completion", "llama-perplexity", "test-backend-ops")
$UP = "74e7f44650e264c311e777cd894e24f9847dc050"
New-Item -ItemType Directory -Force -Path $OUT, "$W\bins" | Out-Null
function Say($s) { Write-Host $s; Add-Content -Encoding utf8 -Path "$OUT\build_status.txt" -Value $s }
$PY = "C:\Program Files\Python312\python.exe"
Get-CimInstance Win32_ComputerSystem | ForEach-Object { Say "RAM $($_.TotalPhysicalMemory) procs $($_.NumberOfLogicalProcessors)" }
Get-CimInstance Win32_VideoController | ForEach-Object { Say "GPU $($_.Name) driver $($_.DriverVersion)" }
Get-CimInstance Win32_OperatingSystem | ForEach-Object { Say "OS $($_.Caption) $($_.Version)" }

$ROCM_VER = "10.2.0a20261017"
$t0 = Get-Date
& curl.exe -fL --retry 5 -s -S -o "$W\rocm.tar.gz" "https://nightly.repo.amd.com/rocm/core/tarball/therock-dist-windows-gfx1151-$ROCM_VER.tar.gz"
Say "TheRock tarball rc=$LASTEXITCODE"
$ROCM = "$W\rocm"
New-Item -ItemType Directory -Force -Path $ROCM | Out-Null
tar.exe -xzf "$W\rocm.tar.gz" -C $ROCM --strip-components=1
Remove-Item -Force "$W\rocm.tar.gz"
Say "TheRock $ROCM_VER extracted in $([int]((Get-Date) - $t0).TotalSeconds) s"
$CLANG = "$ROCM\lib\llvm\bin\clang.exe"; $CLANGXX = "$ROCM\lib\llvm\bin\clang++.exe"
if (-not (Test-Path $CLANG)) { Say "FATAL no clang at $CLANG"; exit 1 }
$vsp = (& "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe" -latest -version "[17.0,18.0)" -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath)
$vc = if ($vsp) { "$vsp\VC\Auxiliary\Build\vcvars64.bat" } else { "${env:ProgramFiles(x86)}\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" }
Say "vcvars $vc"
cmd /c "`"$vc`" >nul 2>&1 && set" | ForEach-Object { if ($_ -match '^([^=]+)=(.*)$') { [Environment]::SetEnvironmentVariable($matches[1], $matches[2]) } }
$env:HIP_PATH = $ROCM; $env:ROCM_PATH = $ROCM; $env:HIP_PLATFORM = "amd"
$env:PATH = "$ROCM\bin;$ROCM\lib\llvm\bin;$env:PATH"
Say ((& $CLANG --version) -join " | ")
Say "cmake $((& cmake --version) | Select-Object -First 1) ninja $(& ninja --version)"
$ocml = Get-ChildItem -Path $ROCM -Recurse -Filter "ocml.bc" -ErrorAction SilentlyContinue | Select-Object -First 1
if ($null -eq $ocml) { Say "FATAL no ocml.bc"; exit 1 }
$ROCMF = $ROCM.Replace('\', '/'); $BCF = $ocml.DirectoryName.Replace('\', '/')
$env:HIP_DEVICE_LIB_PATH = $ocml.DirectoryName
$HFLAGS = "--rocm-path=$ROCMF --rocm-device-lib-path=$BCF -Wno-unused-command-line-argument"

New-Item -ItemType Directory -Force -Path $S | Out-Null
git -C $S init -q
git -C $S config core.autocrlf false
git -C $S config user.email ci@example.invalid
git -C $S config user.name ci
git -C $S remote add origin https://github.com/ggml-org/llama.cpp
git -C $S fetch -q --depth 1 origin $UP
git -C $S checkout -q --detach FETCH_HEAD
if ((git -C $S rev-parse HEAD).Trim() -ne $UP) { Say "FATAL upstream checkout"; exit 1 }
$TREES = Get-Content -Encoding utf8 "$L\TREES"
function Check($name) {
  $t = (git -C $S write-tree).Trim()
  $want = (($TREES | Where-Object { $_.StartsWith("$name ") }) -split " ")[1]
  Say "tree $name $t want $want $(if ($t -eq $want) { 'MATCH' } else { 'MISMATCH' })"
  return ($t -eq $want)
}
curl.exe -fsSL -o "$W\relocate_kpack.py" "https://raw.githubusercontent.com/unslothai/llama.cpp/f95b52162ed4b916a58d4f16b72662483cc55075/scripts/unsloth/relocate_kpack.py"
function Build($name) {
  $t0 = Get-Date
  cmake --build $B --target @TARGETS -j 32 *> "$OUT\build_$name.log"
  $rc = $LASTEXITCODE
  Say "build $name rc=$rc $([int]((Get-Date) - $t0).TotalSeconds) s"
  if ($rc -ne 0) {
    Get-Content "$OUT\build_$name.log" | Select-String -Pattern "error:|FAILED" -Context 2, 8 | Select-Object -First 30 | ForEach-Object { Say "$_" }
    return $false
  }
  $d = "$W\bins\$name"
  New-Item -ItemType Directory -Force -Path $d | Out-Null
  Copy-Item "$B\bin\*" "$d\" -Recurse -Force
  Copy-Item "$ROCM\bin\*.dll" "$d\" -Force
  foreach ($lib in "rocblas", "hipblaslt") {
    $ld = Get-ChildItem -Path $ROCM -Recurse -Directory -Filter "library" -ErrorAction SilentlyContinue | Where-Object { $_.Parent.Name -eq $lib } | Select-Object -First 1
    if ($ld) { New-Item -ItemType Directory -Force -Path "$d\$lib" | Out-Null; Copy-Item -Path $ld.FullName -Destination "$d\$lib\library" -Recurse -Force }
  }
  & $PY "$W\relocate_kpack.py" --bundle $d --kpack-src "$ROCM\.kpack" --archs gfx1151 *>> "$OUT\kpack.log"
  Say "$name kpack rc=$LASTEXITCODE"
  foreach ($t in $TARGETS) { if (-not (Test-Path "$d\$t.exe")) { Say "FATAL missing $t.exe ($name)"; return $false } }
  Get-ChildItem "$d\*.exe", "$d\ggml*.dll", "$d\llama*.dll" | ForEach-Object { Say "$name $($_.Name) $((Get-FileHash $_.FullName -Algorithm MD5).Hash)" }
  return $true
}

git -C $S apply --index --whitespace=nowarn "$L\base_vs_b12969.patch"
if ($LASTEXITCODE -ne 0) { Say "FATAL base patch"; exit 1 }
if (-not (Check "base")) { exit 1 }
git -C $S commit -q -m base
$t0 = Get-Date
cmake -S $S -B $B -G Ninja -DCMAKE_BUILD_TYPE=Release `
  "-DCMAKE_C_COMPILER=$CLANG" "-DCMAKE_CXX_COMPILER=$CLANGXX" "-DCMAKE_HIP_COMPILER=$CLANGXX" `
  "-DCMAKE_PREFIX_PATH=$ROCM" "-DROCM_DIR=$ROCM" "-DCMAKE_C_FLAGS=-Wno-error=incompatible-pointer-types" `
  "-DCMAKE_CXX_FLAGS=-I$ROCMF/include $HFLAGS" "-DCMAKE_HIP_FLAGS=$HFLAGS" `
  -DGPU_TARGETS=gfx1151 -DAMDGPU_TARGETS=gfx1151 -DBUILD_SHARED_LIBS=ON -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_EXAMPLES=OFF `
  -DGGML_HIP=ON -DGGML_OPENMP=OFF -DGGML_HIP_ROCWMMA_FATTN=OFF -DGGML_NATIVE=ON -DGGML_BACKEND_DL=OFF `
  -DLLAMA_OPENSSL=OFF -DLLAMA_CURL=OFF *> "$OUT\configure.log"
if ($LASTEXITCODE -ne 0) { Get-Content "$OUT\configure.log" -Tail 30; Say "FATAL configure"; exit 1 }
Get-Content -Encoding utf8 "$B\CMakeCache.txt" | Select-String -Pattern "^GGML_HIP|^GGML_NATIVE|^GPU_TARGETS|^CMAKE_BUILD_TYPE|^GGML_BACKEND_DL" | ForEach-Object { Say "cache: $_" }
Say "configure $([int]((Get-Date) - $t0).TotalSeconds) s"
if (-not (Build "base")) { Say "FATAL base build" }
foreach ($v in $VARIANTS) {
  git -C $S reset -q --hard HEAD
  $pv = if ($v.EndsWith("h")) { $v.Substring(0, $v.Length - 1) } else { $v }
  git -C $S apply --index --whitespace=nowarn "$L\${pv}_vs_base.patch"
  if ($LASTEXITCODE -ne 0) { Say "FATAL $v patch"; continue }
  # <v>h = the PR + leo\hipfix.patch (test-only: hip.h maps cudaDriverGetVersion, which #345's HIP path calls and hip.h lacks)
  if ($pv -ne $v) { git -C $S apply --index --whitespace=nowarn "$L\hipfix.patch"; if ($LASTEXITCODE -ne 0) { Say "FATAL $v hipfix"; continue } }
  if (-not (Check $v)) { continue }
  if (-not (Build $v)) { Say "FATAL $v build" }
}
git -C $S reset -q --hard HEAD
foreach ($n in @("base") + $VARIANTS) {
  $sv = "$W\bins\$n\llama-server.exe"
  if (Test-Path $sv) { $op = $env:PATH; $env:PATH = "$W\bins\$n;$op"; $c = (& $sv --list-devices 2>&1 | Out-String); $env:PATH = $op; Say "devices $n : $($c.Trim() -replace "`r?`n", ' | ')" }
}
exit 0
