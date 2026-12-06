# win_build.ps1: TheRock ROCm toolchain, then the pin-set tree (prebuilt source b12966-mix-e49c75f) + pp\src\<patch>:
#   bins\mmvf = mmvf.diff, gfx1151, test-backend-ops + llama-completion (run afterwards)
$ErrorActionPreference = "Continue"
$W = $env:AMD_CI_WORK; $OUT = "$W\out"
New-Item -ItemType Directory -Force -Path $OUT, "$W\bins" | Out-Null
function Log($s) { Write-Host $s; Add-Content -Encoding utf8 -Path "$OUT\build_win.txt" -Value $s }
$PY = "C:\Program Files\Python312\python.exe"
& $PY -m venv "$W\venv"
$VP = "$W\venv\Scripts\python.exe"
& $VP -m pip install -q --index-url https://rocm.nightlies.amd.com/v2/gfx1151/ "rocm[libraries,devel]" *> "$OUT\therock_pip.log"
if ($LASTEXITCODE -ne 0) { Get-Content "$OUT\therock_pip.log" -Tail 20; Log "FATAL TheRock pip"; exit 1 }
& "$W\venv\Scripts\rocm-sdk.exe" init *> "$OUT\therock_init.log"
$ROCM = (& "$W\venv\Scripts\rocm-sdk.exe" path --root).Trim()
Log "TheRock root $ROCM"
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
$fail = 0
foreach ($arm in @(,@("mmvf", "mmvf.diff", "gfx1151", "test-backend-ops llama-completion"))) {
  $name = $arm[0]; $patch = $arm[1]; $arch = $arm[2]; $tgt = $arm[3].Split(" ")
  $SRC = "$W\src_$name"
  New-Item -ItemType Directory -Force -Path $SRC | Out-Null
  & curl.exe -fL --retry 5 -s -S -o "$W\mix_$name.tgz" "https://github.com/unslothai/llama.cpp/releases/download/b12966-mix-e49c75f/llama.cpp-source-b12966-mix-e49c75f.tar.gz"
  tar -xzf "$W\mix_$name.tgz" -C $SRC --strip-components=1
  if (-not (Test-Path "$SRC\CMakeLists.txt")) { Log "FATAL $name mix source"; $fail++; continue }
  $env:HF_UI_VERSION = "b12973"
  git -C $SRC init -q
  git -C $SRC config core.autocrlf false
  $PF = "$env:GITHUB_WORKSPACE\pp\src\$patch"
  git -C $SRC apply --whitespace=nowarn $PF
  if ($LASTEXITCODE -ne 0) { Log "FATAL $name patch does not apply"; $fail++; continue }
  Log "$name base mix + $patch $((Get-FileHash $PF -Algorithm SHA256).Hash.Substring(0,16)) arch $arch"
  $t0 = Get-Date
  cmake -S $SRC -B "$SRC\build" -G Ninja -DCMAKE_BUILD_TYPE=Release `
    "-DCMAKE_C_COMPILER=$CLANG" "-DCMAKE_CXX_COMPILER=$CLANGXX" "-DCMAKE_HIP_COMPILER=$CLANGXX" `
    "-DCMAKE_PREFIX_PATH=$ROCM" "-DROCM_DIR=$ROCM" "-DCMAKE_CXX_FLAGS=$HFLAGS" "-DCMAKE_HIP_FLAGS=$HFLAGS" `
    -DGGML_HIP=ON "-DAMDGPU_TARGETS=$arch" "-DGPU_TARGETS=$arch" `
    -DBUILD_SHARED_LIBS=OFF -DLLAMA_BUILD_TESTS=ON -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF *> "$OUT\cmake_$name.log"
  if ($LASTEXITCODE -ne 0) { Get-Content "$OUT\cmake_$name.log" -Tail 30; Log "FATAL configure $name"; $fail++; continue }
  cmake --build "$SRC\build" --target $tgt -j 32 *> "$OUT\build_$name.log"
  $brc = $LASTEXITCODE
  $nw = (Select-String -Path "$OUT\build_$name.log" -Pattern "warning:" -SimpleMatch | Measure-Object).Count
  Log "$name build rc=$brc warnings=$nw $([int]((Get-Date) - $t0).TotalSeconds) s"
  if ($brc -ne 0) { Get-Content "$OUT\build_$name.log" | Select-String -Pattern "error|FAILED" | Select-Object -First 40 | ForEach-Object { Log "$_" }; $fail++; continue }
  New-Item -ItemType Directory -Force -Path "$W\bins\$name" | Out-Null
  Copy-Item "$SRC\build\bin\*" "$W\bins\$name\" -Recurse
  Copy-Item "$ROCM\bin\*.dll" "$W\bins\$name\" -Force
  Add-Content -Encoding utf8 -Path "$W\binargs.txt" -Value "--bin=$name=$W\bins\$name"
  Log "BUILD_OK $name"
}
$rb = Get-ChildItem -Path $ROCM -Recurse -Directory -Filter "library" -ErrorAction SilentlyContinue | Where-Object { $_.Parent.Name -eq "rocblas" } | Select-Object -First 1
$hl = Get-ChildItem -Path $ROCM -Recurse -Directory -Filter "library" -ErrorAction SilentlyContinue | Where-Object { $_.Parent.Name -eq "hipblaslt" } | Select-Object -First 1
if ($rb) { Add-Content -Path $env:GITHUB_ENV -Value "ROCBLAS_TENSILE_LIBPATH=$($rb.FullName)" }
if ($hl) { Add-Content -Path $env:GITHUB_ENV -Value "HIPBLASLT_TENSILE_LIBPATH=$($hl.FullName)" }
exit $fail
