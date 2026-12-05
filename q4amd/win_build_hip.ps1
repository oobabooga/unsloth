# win_build_hip.ps1: TheRock ROCm (gfx1151) toolchain, then the prebuilt's source (b12966-mix-e49c75f release tarball) built twice:
#   bins\mbase  = the source as released
#   bins\mfix   = the source plus q4amd\src\$env:Q4_PATCH (incremental rebuild)
# Each bin dir gets TheRock's runtime DLLs beside the exes (Windows searches the exe dir before System32).
# Writes binargs lines (--bin=NAME=DIR) to $W\binargs_built.txt and a log to $W\out\build_hip.txt.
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
$t0 = Get-Date
cmake -S $SRC -B "$SRC\build" -G Ninja -DCMAKE_BUILD_TYPE=Release `
  "-DCMAKE_C_COMPILER=$CLANG" "-DCMAKE_CXX_COMPILER=$CLANGXX" "-DCMAKE_HIP_COMPILER=$CLANGXX" `
  "-DCMAKE_PREFIX_PATH=$ROCM" "-DROCM_DIR=$ROCM" "-DCMAKE_CXX_FLAGS=$HFLAGS" "-DCMAKE_HIP_FLAGS=$HFLAGS" `
  -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1151 -DGPU_TARGETS=gfx1151 -DGGML_HIP_ROCWMMA_FATTN=OFF `
  -DBUILD_SHARED_LIBS=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF *> "$OUT\cmake_hip.log"
if ($LASTEXITCODE -ne 0) { Get-Content "$OUT\cmake_hip.log" -Tail 30; Log "FATAL configure"; exit 1 }
cmake --build "$SRC\build" --target llama-server llama-bench -j 32 *> "$OUT\build_mbase.log"
if ($LASTEXITCODE -ne 0) { Get-Content "$OUT\build_mbase.log" | Select-String -Pattern "error|FAILED" | Select-Object -First 40; Log "FATAL build mbase"; exit 1 }
Log "mbase build $([int]((Get-Date) - $t0).TotalSeconds) s"
New-Item -ItemType Directory -Force -Path "$W\bins\mbase", "$W\bins\mfix" | Out-Null
Copy-Item "$SRC\build\bin\*" "$W\bins\mbase\" -Recurse
git -C $SRC apply --whitespace=nowarn "$env:GITHUB_WORKSPACE\q4amd\src\$env:Q4_PATCH"
if ($LASTEXITCODE -ne 0) { Log "FATAL patch $env:Q4_PATCH does not apply"; exit 1 }
Log "patch $env:Q4_PATCH $((Get-FileHash "$env:GITHUB_WORKSPACE\q4amd\src\$env:Q4_PATCH" -Algorithm SHA256).Hash.Substring(0,16))"
$t0 = Get-Date
cmake --build "$SRC\build" --target llama-server llama-bench -j 32 *> "$OUT\build_mfix.log"
if ($LASTEXITCODE -ne 0) { Get-Content "$OUT\build_mfix.log" | Select-String -Pattern "error|FAILED" | Select-Object -First 40; Log "FATAL build mfix"; exit 1 }
Log "mfix rebuild $([int]((Get-Date) - $t0).TotalSeconds) s"
Copy-Item "$SRC\build\bin\*" "$W\bins\mfix\" -Recurse
foreach ($s in "mbase", "mfix") { Copy-Item "$ROCM\bin\*.dll" "$W\bins\$s\" -Force }
$rb = Get-ChildItem -Path $ROCM -Recurse -Directory -Filter "library" -ErrorAction SilentlyContinue | Where-Object { $_.Parent.Name -eq "rocblas" } | Select-Object -First 1
$hl = Get-ChildItem -Path $ROCM -Recurse -Directory -Filter "library" -ErrorAction SilentlyContinue | Where-Object { $_.Parent.Name -eq "hipblaslt" } | Select-Object -First 1
if ($rb) { Add-Content -Path $env:GITHUB_ENV -Value "ROCBLAS_TENSILE_LIBPATH=$($rb.FullName)"; Log "rocblas lib $($rb.FullName)" }
if ($hl) { Add-Content -Path $env:GITHUB_ENV -Value "HIPBLASLT_TENSILE_LIBPATH=$($hl.FullName)"; Log "hipblaslt lib $($hl.FullName)" }
Get-ChildItem "$W\bins\*\llama-server.exe" | ForEach-Object { Log "$($_.FullName) $((Get-FileHash $_.FullName -Algorithm MD5).Hash)" }
Set-Content -Encoding utf8 -Path "$W\binargs_built.txt" -Value @("--bin=mbase=$W\bins\mbase", "--bin=mfix=$W\bins\mfix")
exit 0
