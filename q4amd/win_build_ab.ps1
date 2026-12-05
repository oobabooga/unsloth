# win_build_ab.ps1: TheRock ROCm (gfx1151) toolchain, then the prebuilt's public source (b12966-mix-e49c75f release tarball) plus
# q4amd\src\$env:AB_SRC (the GGML_HIP_MMVQ_VDR4 opt-in, default OFF) built twice from one tree; the only difference is the flag:
#   bins\wbase = -DGGML_HIP_MMVQ_VDR4=OFF      bins\wv4 = -DGGML_HIP_MMVQ_VDR4=ON (same build dir, reconfigured)
# Each bin dir gets TheRock's runtime DLLs beside the exes (Windows searches the exe dir before System32).
$ErrorActionPreference = "Continue"
$W = $env:AMD_CI_WORK; $OUT = "$W\out"
New-Item -ItemType Directory -Force -Path $OUT, "$W\bins" | Out-Null
function Log($s) { Write-Host $s; Add-Content -Encoding utf8 -Path "$OUT\build_hip.txt" -Value $s }
$PY = "C:\Program Files\Python312\python.exe"
& $PY -m venv "$W\venv"
$VP = "$W\venv\Scripts\python.exe"
$t0 = Get-Date
& $VP -m pip install -q --index-url https://rocm.nightlies.amd.com/v2/gfx1151/ "rocm[libraries,devel]" *> "$OUT\therock_pip.log"
if ($LASTEXITCODE -ne 0) { Get-Content "$OUT\therock_pip.log" -Tail 20; Log "FATAL TheRock pip"; exit 1 }
& "$W\venv\Scripts\rocm-sdk.exe" init *> "$OUT\therock_init.log"
$ROCM = (& "$W\venv\Scripts\rocm-sdk.exe" path --root).Trim()
Log "TheRock $([int]((Get-Date) - $t0).TotalSeconds) s, root $ROCM"
& $VP -m pip list 2>$null | Select-String -Pattern "rocm" | ForEach-Object { Log "$_" }
$CLANG = "$ROCM\lib\llvm\bin\clang.exe"; $CLANGXX = "$ROCM\lib\llvm\bin\clang++.exe"
if (-not (Test-Path $CLANG)) { Log "FATAL no clang at $CLANG"; exit 1 }
$vc = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
cmd /c "`"$vc`" >nul 2>&1 && set" | ForEach-Object { if ($_ -match '^([^=]+)=(.*)$') { [Environment]::SetEnvironmentVariable($matches[1], $matches[2]) } }
$env:HIP_PATH = $ROCM; $env:ROCM_PATH = $ROCM; $env:HIP_PLATFORM = "amd"
$env:PATH = "$ROCM\bin;$ROCM\lib\llvm\bin;$env:PATH"
$ocml = Get-ChildItem -Path $ROCM -Recurse -Filter "ocml.bc" -ErrorAction SilentlyContinue | Select-Object -First 1
if ($null -eq $ocml) { Log "FATAL no ocml.bc"; exit 1 }
$env:HIP_DEVICE_LIB_PATH = $ocml.DirectoryName
$ROCMF = $ROCM.Replace('\', '/'); $BCF = $ocml.DirectoryName.Replace('\', '/')
$HFLAGS = "--rocm-path=$ROCMF --rocm-device-lib-path=$BCF -Wno-unused-command-line-argument"

$SRC = "$W\msrc"
New-Item -ItemType Directory -Force -Path $SRC | Out-Null
& curl.exe -fL --retry 5 -s -S -o "$W\msrc.tgz" "https://github.com/unslothai/llama.cpp/releases/download/b12966-mix-e49c75f/llama.cpp-source-b12966-mix-e49c75f.tar.gz"
tar -xzf "$W\msrc.tgz" -C $SRC --strip-components=1
if (-not (Test-Path "$SRC\CMakeLists.txt")) { Log "FATAL mix source"; exit 1 }
git -C $SRC init -q
git -C $SRC config core.autocrlf false
$PATCH = "$env:GITHUB_WORKSPACE\q4amd\src\$env:AB_SRC"
git -C $SRC apply --whitespace=nowarn $PATCH
if ($LASTEXITCODE -ne 0) { Log "FATAL patch $env:AB_SRC does not apply"; exit 1 }
Log "patch $env:AB_SRC $((Get-FileHash $PATCH -Algorithm SHA256).Hash.Substring(0,16))"
$TGT = @("llama-bench", "llama-batched-bench", "llama-completion", "test-backend-ops")
New-Item -ItemType Directory -Force -Path "$W\bins\wbase", "$W\bins\wv4" | Out-Null
foreach ($arm in @(@("wbase", "OFF"), @("wv4", "ON"))) {
  $name = $arm[0]; $flag = $arm[1]
  $t0 = Get-Date
  cmake -S $SRC -B "$SRC\build" -G Ninja -DCMAKE_BUILD_TYPE=Release `
    "-DCMAKE_C_COMPILER=$CLANG" "-DCMAKE_CXX_COMPILER=$CLANGXX" "-DCMAKE_HIP_COMPILER=$CLANGXX" `
    "-DCMAKE_PREFIX_PATH=$ROCM" "-DROCM_DIR=$ROCM" "-DCMAKE_CXX_FLAGS=$HFLAGS" "-DCMAKE_HIP_FLAGS=$HFLAGS" `
    -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1151 -DGPU_TARGETS=gfx1151 "-DGGML_HIP_MMVQ_VDR4=$flag" `
    -DBUILD_SHARED_LIBS=OFF -DLLAMA_BUILD_TESTS=ON -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF *> "$OUT\cmake_$name.log"
  if ($LASTEXITCODE -ne 0) { Get-Content "$OUT\cmake_$name.log" -Tail 30; Log "FATAL configure $name"; exit 1 }
  Select-String -Path "$SRC\build\CMakeCache.txt" -Pattern "GGML_HIP_MMVQ_VDR4|GGML_HIP_GRAPHS|GGML_HIP_NO_VMM" | ForEach-Object { Log "$name $($_.Line)" }
  cmake --build "$SRC\build" --target $TGT -j 32 *> "$OUT\build_$name.log"
  if ($LASTEXITCODE -ne 0) { Get-Content "$OUT\build_$name.log" | Select-String -Pattern "error|FAILED" | Select-Object -First 40; Log "FATAL build $name"; exit 1 }
  Log "$name build $([int]((Get-Date) - $t0).TotalSeconds) s"
  $ndef = (Select-String -Path "$SRC\build\build.ninja" -Pattern "-DGGML_HIP_MMVQ_VDR4" -SimpleMatch | Measure-Object).Count
  if (($flag -eq "ON" -and $ndef -eq 0) -or ($flag -eq "OFF" -and $ndef -ne 0)) { Log "FATAL $name VDR4=$flag but $ndef compile lines define it"; exit 1 }
  $nsrc = (Select-String -Path "$SRC\ggml\src\ggml-cuda\vecdotq.cuh", "$SRC\ggml\src\ggml-cuda\mmvq.cu" -Pattern "GGML_CUDA_MMVQ_KQ_VDR4" -SimpleMatch | Measure-Object).Count
  if ($nsrc -lt 4) { Log "FATAL $name patched source markers missing ($nsrc)"; exit 1 }
  Log "$name asserts ok: VDR4 compile defines $ndef, source markers $nsrc"
  Copy-Item "$SRC\build\bin\*" "$W\bins\$name\" -Recurse
  Copy-Item "$ROCM\bin\*.dll" "$W\bins\$name\" -Force
}
$rb = Get-ChildItem -Path $ROCM -Recurse -Directory -Filter "library" -ErrorAction SilentlyContinue | Where-Object { $_.Parent.Name -eq "rocblas" } | Select-Object -First 1
$hl = Get-ChildItem -Path $ROCM -Recurse -Directory -Filter "library" -ErrorAction SilentlyContinue | Where-Object { $_.Parent.Name -eq "hipblaslt" } | Select-Object -First 1
if ($rb) { Add-Content -Path $env:GITHUB_ENV -Value "ROCBLAS_TENSILE_LIBPATH=$($rb.FullName)"; Log "rocblas lib $($rb.FullName)" }
if ($hl) { Add-Content -Path $env:GITHUB_ENV -Value "HIPBLASLT_TENSILE_LIBPATH=$($hl.FullName)"; Log "hipblaslt lib $($hl.FullName)" }
Get-ChildItem "$W\bins\*\llama-bench.exe" | ForEach-Object { Log "$($_.FullName) $((Get-FileHash $_.FullName -Algorithm MD5).Hash)" }
Set-Content -Encoding utf8 -Path "$W\binargs_built.txt" -Value @("--bin=wbase=$W\bins\wbase", "--bin=wv4=$W\bins\wv4")
exit 0
