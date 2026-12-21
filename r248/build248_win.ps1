# build248_win.ps1 (AMD CI Windows, GPU masked): row 248 (g15 r40 40a GGML_HIP_MMVQ_MULTI). Public r14.2 release source
# llama.cpp-source-b13171-mix-036ab38.tar.gz (sha256 checked) + 40a-hip-mmvq-multi.patch (git apply --check first), built for gfx1151 on
# Windows 11 with AMD's public TheRock nightly + its clang, VS 2022 vcvars64, Ninja (recipe of the gemm-w Windows HIP build).
# Output: $AMD_CI_WORK\art\r248_hip\ (exe + dll) and art\info_r248_hip\.
$ErrorActionPreference = "Continue"
$W = $env:AMD_CI_WORK; $J = "$env:GITHUB_WORKSPACE\r248"; $P = "$W\art\r248_hip"; $I = "$W\art\info_r248_hip"
New-Item -ItemType Directory -Force -Path $I, $P | Out-Null
function Log($s) { Write-Host $s; Add-Content -Encoding utf8 -Path "$I\build.txt" -Value $s }
$t00 = Get-Date
Log "RUNNER_OS='$env:RUNNER_OS' RUNNER_NAME='$env:RUNNER_NAME' W=$W"
$PY = $env:AMD_CI_PY
if (-not $PY -or -not (Test-Path -LiteralPath $PY)) { Log "FATAL: no system Python"; exit 1 }
$SRC = "$W\src142.tar.gz"
& curl.exe -fL --retry 5 -s -S -o $SRC "https://github.com/unslothai/llama.cpp/releases/download/b13171-mix-036ab38/llama.cpp-source-b13171-mix-036ab38.tar.gz"
$sha = (Get-FileHash -Algorithm SHA256 $SRC).Hash.ToLower()
Log "src sha256 $sha"
if ($sha -ne "06ed75bbe9674302970743d8bc8f1d4e5c45271eff6e7c76603c2544407447a2") { Log "FATAL: source tarball sha"; exit 1 }
$psha = (Get-FileHash -Algorithm SHA256 "$J\40a-hip-mmvq-multi.patch").Hash.ToLower()
if ($psha -ne "0076ab6579b73ea6679fbf8f18df57eafb2b4a80083eddc23f4a01befc6bab73") { Log "FATAL: patch sha $psha"; exit 1 }
& $PY -m venv "$W\bvenv"
& "$W\bvenv\Scripts\python.exe" -m pip install -q cmake ninja *> "$I\pip.log"
$env:PATH = "$W\bvenv\Scripts;$env:PATH"
Log "cmake $((& cmake --version | Select-Object -First 1)) ninja $(& ninja --version)"
$S = "$W\src248"
New-Item -ItemType Directory -Force -Path $S | Out-Null
tar.exe -xzf $SRC -C $S --strip-components=1
Push-Location $S
& git.exe init -q
& git.exe -c core.autocrlf=false apply --check "$J\40a-hip-mmvq-multi.patch" *> "$I\apply_check.txt"
$ac = $LASTEXITCODE
& git.exe -c core.autocrlf=false apply "$J\40a-hip-mmvq-multi.patch" *> "$I\apply.txt"
$ap = $LASTEXITCODE
Pop-Location
Log "40a git apply --check rc=$ac apply rc=$ap"
if ($ac -ne 0 -or $ap -ne 0) { Get-Content "$I\apply_check.txt" | ForEach-Object { Log "  $_" }; Log "FATAL: patch"; exit 1 }
if (-not (Select-String -Path "$S\ggml\src\ggml-cuda\ggml-cuda.cu" -Pattern "GGML_HIP_MMVQ_MULTI engaged" -Quiet)) { Log "FATAL: no engagement line"; exit 1 }
$ROCM_VER = "10.3.0a20261107"
$t0 = Get-Date
& curl.exe -fL --retry 5 -s -S -o "$W\rocm.tar.gz" "https://nightly.repo.amd.com/rocm/core/tarball/therock-dist-windows-gfx1151-$ROCM_VER.tar.gz"
Log "TheRock $ROCM_VER tarball rc=$LASTEXITCODE size $((Get-Item "$W\rocm.tar.gz").Length)"
$ROCM = "$W\rocm"
New-Item -ItemType Directory -Force -Path $ROCM | Out-Null
tar.exe -xzf "$W\rocm.tar.gz" -C $ROCM --strip-components=1
Remove-Item -Force "$W\rocm.tar.gz"
Log "TheRock extracted in $([int]((Get-Date) - $t0).TotalSeconds) s"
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
cmake -S $S -B "$S\build" -G Ninja -DCMAKE_BUILD_TYPE=Release -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_UI=OFF `
  "-DCMAKE_C_COMPILER=$CLANG" "-DCMAKE_CXX_COMPILER=$CLANGXX" "-DCMAKE_HIP_COMPILER=$CLANGXX" `
  "-DCMAKE_PREFIX_PATH=$ROCM" "-DROCM_DIR=$ROCM" "-DCMAKE_C_FLAGS=-Wno-error=incompatible-pointer-types" `
  "-DCMAKE_CXX_FLAGS=-I$ROCMF/include $HFLAGS" "-DCMAKE_HIP_FLAGS=$HFLAGS" `
  -DGPU_TARGETS=gfx1151 -DAMDGPU_TARGETS=gfx1151 -DBUILD_SHARED_LIBS=ON -DLLAMA_BUILD_TESTS=ON `
  -DGGML_HIP=ON -DGGML_OPENMP=OFF -DGGML_CUDA_FORCE_CUBLAS=OFF -DGGML_RPC=OFF -DGGML_HIP_ROCWMMA_FATTN=OFF -DGGML_NATIVE=ON `
  -DGGML_BACKEND_DL=OFF -DGGML_CCACHE=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_CURL=OFF *> "$I\configure.log"
if ($LASTEXITCODE -ne 0) { Get-Content "$I\configure.log" -Tail 30 | ForEach-Object { Log "  $_" }; Log "FATAL: configure"; exit 2 }
$T = @("llama-server", "test-backend-ops")
$tb = Get-Date
cmake --build "$S\build" -j 32 --target $T -- -k 0 *> "$I\build.log"
$brc = $LASTEXITCODE
Log "build rc=$brc $([int]((Get-Date) - $tb).TotalSeconds) s"
Get-Content "$I\build.log" | Select-String -Pattern "FAILED:|error:" | Select-Object -First 30 | ForEach-Object { Log "  $_" }
foreach ($x in $T) { Log "$x.exe built=$(Test-Path "$S\build\bin\$x.exe")" }
if (-not (Test-Path "$S\build\bin\llama-server.exe") -or -not (Test-Path "$S\build\bin\test-backend-ops.exe")) { Log "FATAL: missing exe"; exit 3 }
Copy-Item "$S\build\bin\*.exe" "$P\" -Force
Copy-Item "$S\build\bin\*.dll" "$P\" -Force
$hit = Select-String -Path "$P\ggml-hip.dll", "$P\ggml.dll" -Pattern "GGML_HIP_MMVQ_MULTI" -SimpleMatch -Quiet -ErrorAction SilentlyContinue
Log "switch string in ggml dlls: $hit"
Get-ChildItem $P | ForEach-Object { "$($_.Name) $($_.Length)" } | Set-Content -Encoding utf8 "$I\pack_ls.txt"
Log "packed $((Get-ChildItem $P).Count) files; total $([int]((Get-Date) - $t00).TotalSeconds) s"
Log "=== BUILD DONE rc=$brc ==="
exit 0
