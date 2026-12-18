# SPDX-License-Identifier: AGPL-3.0-only
# build_vk_win.ps1 (AMD CI, GPU masked): the same gw\src.tar.gz (sha256 checked) + gw\94-vk-direct512.patch (sha256 checked; r12 round 94
# "94-vk-direct512", opt-in GGML_VK_FA_DIRECT_512=1, unset / 0 / other values keep stock behavior) built for Windows x64 Vulkan.
# Vulkan SDK 1.4.357.0 installed under $AMD_CI_WORK\VulkanSDK with the LunarG installer's --root (KHR coopmat glslc), purged after the
# build. VS 2022 vcvars64, Ninja, MSVC. Tests ON. Backends linked into ggml.dll (GGML_BACKEND_DL=OFF).
# The tree already carries MSVC branches for the expert-pool atomics (cpx_load_acquire / cpx_store_release), so the bundle-4
# msvc_atomic_shim.patch is not needed here. Output: $AMD_CI_WORK\art\gw_vk\ (exe + dll) and art\info_gw_vk\.
$ErrorActionPreference = "Continue"
$W = $env:AMD_CI_WORK; $J = "$env:GITHUB_WORKSPACE\gw"; $P = "$W\art\gw_vk"; $I = "$W\art\info_gw_vk"
New-Item -ItemType Directory -Force -Path $P, $I | Out-Null
function Log($s) { Write-Host $s; Add-Content -Encoding utf8 -Path "$I\build.txt" -Value $s }
$t00 = Get-Date
Log "RUNNER_NAME='$env:RUNNER_NAME'"
$PY = $env:AMD_CI_PY
if (-not $PY -or -not (Test-Path -LiteralPath $PY)) { Log "FATAL: no system Python"; exit 1 }
$SRC = "$J\src.tar.gz"
$sha = (Get-FileHash -Algorithm SHA256 $SRC).Hash.ToLower()
$want = (Get-Content -Encoding ascii "$J\src.tar.gz.sha256" | Select-Object -First 1).Trim()
Log "src sha256 $sha want $want"
if ($sha -ne $want) { Log "FATAL: source tarball sha"; exit 1 }
$PATCH = "$J\94-vk-direct512.patch"
$ph = (Get-FileHash -Algorithm SHA256 $PATCH).Hash.ToLower()
Log "patch sha256 $ph"
if ($ph -ne "894b04a2d3183469ddfd2d145c3ceeeeac1af08a985805ce75f27ec3f07df32a") { Log "FATAL: patch sha"; exit 1 }
& $PY -m venv "$W\bvenv"
& "$W\bvenv\Scripts\python.exe" -m pip install -q cmake ninja *> "$I\pip.log"
$env:PATH = "$W\bvenv\Scripts;$env:PATH"
$VKV = "1.4.357.0"; $VK = "$W\VulkanSDK\$VKV"
& curl.exe -fL --retry 5 -s -S -o "$W\vksdk.exe" "https://sdk.lunarg.com/sdk/download/$VKV/windows/vulkansdk-windows-X64-$VKV.exe"
Log "vulkan sdk installer rc=$LASTEXITCODE size $((Get-Item "$W\vksdk.exe").Length)"
$t0 = Get-Date
$vkp = Start-Process -FilePath "$W\vksdk.exe" -ArgumentList @("--root", $VK, "--accept-licenses", "--default-answer", "--confirm-command", "install") -Wait -PassThru -NoNewWindow
Log "vulkan sdk install rc=$($vkp.ExitCode) in $([int]((Get-Date) - $t0).TotalSeconds) s; glslc=$(Test-Path "$VK\Bin\glslc.exe")"
if (-not (Test-Path "$VK\Bin\glslc.exe")) { Log "FATAL: no glslc"; exit 1 }
$env:VULKAN_SDK = $VK; $env:PATH = "$VK\Bin;$env:PATH"
$vsp = (& "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe" -latest -version "[17.0,18.0)" -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath)
$vc = if ($vsp) { "$vsp\VC\Auxiliary\Build\vcvars64.bat" } else { "${env:ProgramFiles(x86)}\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" }
Log "vcvars $vc exists=$(Test-Path $vc)"
if (-not (Test-Path $vc)) { Log "FATAL: no VS 2022 vcvars64.bat"; exit 1 }
cmd /c "`"$vc`" >nul 2>&1 && set" | ForEach-Object { if ($_ -match '^([^=]+)=(.*)$') { [Environment]::SetEnvironmentVariable($matches[1], $matches[2]) } }
$S0 = "$W\src_vk"
New-Item -ItemType Directory -Force -Path $S0 | Out-Null
tar.exe -xzf $SRC -C $S0
$S = "$S0\llama.cpp"
Log "source unpacked: $(Test-Path "$S\CMakeLists.txt")"
Push-Location $S; & git apply --check --whitespace=nowarn $PATCH *> "$I\apply_check.log"; $crc = $LASTEXITCODE
& git apply --whitespace=nowarn $PATCH *> "$I\apply.log"; $arc = $LASTEXITCODE; Pop-Location
Log "git apply --check rc=$crc apply rc=$arc $((Get-Content "$I\apply.log") -join ' | ')"
if ($arc -ne 0) { Log "FATAL: patch"; exit 2 }
$mk = (Select-String -Path "$S\ggml\src\ggml-vulkan\ggml-vulkan.cpp" -SimpleMatch -Pattern "selected direct512 CM1 prefill" | Measure-Object).Count
Log "patched source carries the engagement marker: $mk line(s)"
if ($mk -lt 1) { Log "FATAL: patched source has no marker"; exit 2 }
cmake -S $S -B "$S\build" -G Ninja -DCMAKE_BUILD_TYPE=Release -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_UI=OFF `
  -DGGML_VULKAN=ON -DGGML_NATIVE=ON -DGGML_BACKEND_DL=OFF -DBUILD_SHARED_LIBS=ON -DGGML_RPC=OFF -DGGML_CCACHE=OFF `
  -DLLAMA_BUILD_TESTS=ON -DLLAMA_OPENSSL=OFF -DLLAMA_CURL=OFF *> "$I\configure.log"
if ($LASTEXITCODE -ne 0) { Get-Content "$I\configure.log" -Tail 40 | ForEach-Object { Log "  $_" }; Log "FATAL: configure"; exit 3 }
Get-Content "$I\configure.log" | Select-String -Pattern "coopmat|cooperative|GL_KHR|GL_NV" | ForEach-Object { Log "configure: $_" }
Get-Content -Encoding utf8 "$S\build\CMakeCache.txt" | Select-String -Pattern "^GGML_VULKAN|COOPMAT" | ForEach-Object { Log "cache: $_" }
$T = @("llama-server", "llama-bench", "llama-perplexity", "test-backend-ops")
$tb = Get-Date
cmake --build "$S\build" -j 32 --target $T -- -k 0 *> "$I\build.log"
$brc = $LASTEXITCODE
Log "build rc=$brc $([int]((Get-Date) - $tb).TotalSeconds) s"
Get-Content "$I\build.log" | Select-String -Pattern "FAILED:|error C|error:" | Select-Object -First 30 | ForEach-Object { Log "  $_" }
foreach ($x in $T) { Log "$x.exe built=$(Test-Path "$S\build\bin\$x.exe")" }
$sh = Get-ChildItem -Path "$S\build" -Recurse -Filter "*direct512*" -ErrorAction SilentlyContinue | Select-Object -First 5
Log "direct512 shader build products: $(($sh | ForEach-Object { $_.Name }) -join ' ')"
if (-not (Test-Path "$S\build\bin\llama-server.exe")) { Log "FATAL: no llama-server.exe"; exit 4 }
Copy-Item "$S\build\bin\*.exe" "$P\" -Force
Copy-Item "$S\build\bin\*.dll" "$P\" -Force
Get-ChildItem $P | ForEach-Object { "$($_.Name) $($_.Length)" } | Set-Content -Encoding utf8 "$I\pack_ls.txt"
if (Test-Path "$VK\maintenancetool.exe") { $m = Start-Process -FilePath "$VK\maintenancetool.exe" -ArgumentList @("--accept-licenses", "--default-answer", "--confirm-command", "purge") -Wait -PassThru -NoNewWindow; Log "sdk purge rc=$($m.ExitCode)" }
Log "packed $((Get-ChildItem $P).Count) files; total $([int]((Get-Date) - $t00).TotalSeconds) s"
Log "=== BUILD DONE rc=$brc ==="
exit 0
