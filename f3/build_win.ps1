# build_win.ps1 (verify-rows pin build check: composed r13tl 2d9382fd + pin 81381112 = f54c1234367d; tests on)
# build_win.ps1 (fleet3 AMD): U_r11 = composed round-11 tree 9c5f27b4 (+ #650 HIP fix), HIP gfx1151 on Windows 11, TheRock
# 10.3.0a20261107 (the nightly the round-10 Windows gfx1151 release leg used: job 151298104768 of unslothai/llama.cpp run 49181456757),
# VS 2022 vcvars64, the release cmake flags (GPU_TARGETS gfx1151; BoringSSL off). Output: $env:AMD_CI_WORK\art\u_c12_win\ (llama-server.exe
# and every DLL the build made: llama / ggml / mtmd); the timing job overlays them onto the round-10 release zip (same ROCm DLLs as U_r10).
$ErrorActionPreference = "Continue"
$W = $env:AMD_CI_WORK; $J = "$env:GITHUB_WORKSPACE\f3"; $A = "$W\art"; $I = "$A\info"; $P = "$A\u_c12_win"
New-Item -ItemType Directory -Force -Path $I, $P | Out-Null
function Log($s) { Write-Host $s; Add-Content -Encoding utf8 -Path "$I\build_win.txt" -Value $s }
$t00 = Get-Date
Log "RUNNER_OS='$env:RUNNER_OS' RUNNER_NAME='$env:RUNNER_NAME' W=$W"
$PY = $null
foreach ($c in @("C:\Program Files\Python312\python.exe", "C:\Program Files\Python311\python.exe")) { if (Test-Path -LiteralPath $c) { $PY = $c; break } }
if ($null -eq $PY) { Log "FATAL: no system Python"; exit 1 }
$SRC = if ($env:F3_SRC) { $env:F3_SRC } else { "$J\src_vr.tar.xz" }   # reusable: another tarball + sha
$WANT = if ($env:F3_SRC_SHA) { $env:F3_SRC_SHA } else { "d81c27683ca3d1b2e07d6cfe01a9d235d23c80c9fd58c4e28b8606f7193c468d" }
$sha = (Get-FileHash -Algorithm SHA256 $SRC).Hash.ToLower()
Log "src $SRC sha256 $sha"
if ($sha -ne $WANT) { Log "FATAL: source tarball sha"; exit 1 }
& $PY -m venv "$W\bvenv"
& "$W\bvenv\Scripts\python.exe" -m pip install -q cmake ninja *> "$I\pip.log"
$env:PATH = "$W\bvenv\Scripts;$env:PATH"
Log "cmake $((& cmake --version | Select-Object -First 1)) ninja $(& ninja --version)"
$ROCM_VER = "10.3.0a20261107"
$t0 = Get-Date
& curl.exe -fL --retry 5 -s -S -o "$W\rocm.tar.gz" "https://nightly.repo.amd.com/rocm/core/tarball/therock-dist-windows-gfx1151-$ROCM_VER.tar.gz"
Log "TheRock tarball rc=$LASTEXITCODE size $((Get-Item "$W\rocm.tar.gz").Length)"
$ROCM = "$W\rocm"
New-Item -ItemType Directory -Force -Path $ROCM | Out-Null
tar.exe -xzf "$W\rocm.tar.gz" -C $ROCM --strip-components=1
Remove-Item -Force "$W\rocm.tar.gz"
Log "TheRock $ROCM_VER extracted in $([int]((Get-Date) - $t0).TotalSeconds) s"
$CLANG = "$ROCM\lib\llvm\bin\clang.exe"; $CLANGXX = "$ROCM\lib\llvm\bin\clang++.exe"
if (-not (Test-Path $CLANG)) { Log "FATAL: no clang at $CLANG"; exit 1 }
$vsp = (& "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe" -latest -version "[17.0,18.0)" -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath)
$vc = if ($vsp) { "$vsp\VC\Auxiliary\Build\vcvars64.bat" } else { "${env:ProgramFiles(x86)}\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" }
Log "vcvars $vc exists=$(Test-Path $vc)"
if (-not (Test-Path $vc)) { Log "FATAL: no VS 2022 vcvars64.bat"; exit 1 }
cmd /c "`"$vc`" >nul 2>&1 && set" | ForEach-Object { if ($_ -match '^([^=]+)=(.*)$') { [Environment]::SetEnvironmentVariable($matches[1], $matches[2]) } }
$env:HIP_PATH = $ROCM; $env:ROCM_PATH = $ROCM; $env:HIP_PLATFORM = "amd"
$env:PATH = "$ROCM\bin;$ROCM\lib\llvm\bin;$env:PATH"
Log ((& $CLANG --version) -join " | ")
$ocml = Get-ChildItem -Path $ROCM -Recurse -Filter "ocml.bc" -ErrorAction SilentlyContinue | Select-Object -First 1
if ($null -eq $ocml) { Log "FATAL: no ocml.bc"; exit 1 }
$ROCMF = $ROCM.Replace('\', '/'); $BCF = $ocml.DirectoryName.Replace('\', '/')
$env:HIP_DEVICE_LIB_PATH = $ocml.DirectoryName
$HFLAGS = "--rocm-path=$ROCMF --rocm-device-lib-path=$BCF -Wno-unused-command-line-argument"
$S = "$W\src"
New-Item -ItemType Directory -Force -Path $S | Out-Null
tar.exe -xJf $SRC -C $S
Log "source unpacked: $(Test-Path "$S\CMakeLists.txt")"
cmake -S $S -B "$S\build" -G Ninja -DCMAKE_BUILD_TYPE=Release -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_UI=OFF `
  "-DCMAKE_C_COMPILER=$CLANG" "-DCMAKE_CXX_COMPILER=$CLANGXX" "-DCMAKE_HIP_COMPILER=$CLANGXX" `
  "-DCMAKE_PREFIX_PATH=$ROCM" "-DROCM_DIR=$ROCM" "-DCMAKE_C_FLAGS=-Wno-error=incompatible-pointer-types" `
  "-DCMAKE_CXX_FLAGS=-I$ROCMF/include $HFLAGS" "-DCMAKE_HIP_FLAGS=$HFLAGS" `
  -DGPU_TARGETS=gfx1151 -DAMDGPU_TARGETS=gfx1151 -DBUILD_SHARED_LIBS=ON -DLLAMA_BUILD_TESTS=ON `
  -DGGML_HIP=ON -DGGML_OPENMP=OFF -DGGML_CUDA_FORCE_CUBLAS=OFF -DGGML_RPC=ON -DGGML_HIP_ROCWMMA_FATTN=OFF -DGGML_NATIVE=OFF `
  -DGGML_STATIC=OFF -DGGML_BACKEND_DL=ON -DGGML_CPU_ALL_VARIANTS=ON -DLLAMA_OPENSSL=OFF -DLLAMA_CURL=OFF *> "$I\configure.log"
if ($LASTEXITCODE -ne 0) { Get-Content "$I\configure.log" -Tail 30; Log "FATAL: configure"; exit 2 }
Get-Content -Encoding utf8 "$S\build\CMakeCache.txt" | Select-String -Pattern "^GGML_HIP|^GPU_TARGETS|^AMDGPU_TARGETS" | ForEach-Object { Log "cache: $_" }
$tb = Get-Date
cmake --build "$S\build" -j 32 -- -k 0 *> "$I\build.log"
$brc = $LASTEXITCODE
Log "build rc=$brc $([int]((Get-Date) - $tb).TotalSeconds) s"
Get-Content "$I\build.log" | Select-String -Pattern "FAILED:" | Select-Object -First 20 | ForEach-Object { Log "  $_" }
if (-not (Test-Path "$S\build\bin\llama-server.exe")) { Get-Content "$I\build.log" | Select-String -Pattern "error:" | Select-Object -First 30 | ForEach-Object { Log "  $_" }; Log "FATAL: no llama-server.exe"; exit 3 }
Log "test-backend-ops.exe exists=$(Test-Path "$S\build\bin\test-backend-ops.exe")"
if (-not (Test-Path "$S\build\bin\test-backend-ops.exe")) { Log "FATAL: no test-backend-ops.exe"; exit 4 }
Log "ggml-hip.dll exists=$(Test-Path "$S\build\bin\ggml-hip.dll")"
if (-not (Test-Path "$S\build\bin\ggml-hip.dll")) { Log "FATAL: no ggml-hip.dll"; exit 5 }
if ($brc -ne 0) { Log "FATAL: build rc=$brc"; exit 6 }
Copy-Item "$S\build\bin\llama-server.exe" "$P\" -Force
Copy-Item "$S\build\bin\test-backend-ops.exe" "$P\" -Force
Copy-Item "$S\build\bin\*.dll" "$P\" -Force
Get-ChildItem $P | ForEach-Object { "$($_.Name) $($_.Length)" } | Set-Content -Encoding utf8 "$I\pack_ls.txt"
Log "packed $((Get-ChildItem $P).Count) files; total $([int]((Get-Date) - $t00).TotalSeconds) s"
Log "=== BUILD DONE rc=$brc ==="
exit 0
