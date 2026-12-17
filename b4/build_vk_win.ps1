# build_vk_win.ps1 -Label L [-Patch P] (bundle 4, 12-17): llama.cpp for Windows x64 Vulkan from b4\src_r13_3e2212_op103.tar.xz (round-13 candidate
# wt_pinsim_b13171_s_v2noTL 3e221285dd0d + local GGML_OP_COUNT 102 -> 103 bump), optionally with a patch applied. Vulkan SDK 1.4.357.0 (the release's version) installed under
# $AMD_CI_WORK\VulkanSDK via the LunarG installer's --root, purged after the build. VS 2022 Build Tools vcvars64, Ninja, MSVC.
# Output: $AMD_CI_WORK\art\<Label>\ (every exe/dll of build\bin) + art\info_<Label>\.
param([string]$Label, [string]$Patch = "")
$ErrorActionPreference = "Continue"
$W = $env:AMD_CI_WORK; $K = "$env:GITHUB_WORKSPACE\b4"; $OUTD = "$W\art\$Label"; $I = "$W\art\info_$Label"
New-Item -ItemType Directory -Force -Path $OUTD, $I | Out-Null
function Log($s) { Write-Host $s; Add-Content -Encoding utf8 -Path "$I\build.txt" -Value $s }
$t00 = Get-Date
Log "RUNNER_NAME='$env:RUNNER_NAME' label=$Label patch=$Patch"
$SRC = "$K\src_r13_3e2212_op103.tar.xz"
$sha = (Get-FileHash -Algorithm SHA256 $SRC).Hash.ToLower()
Log "src sha256 $sha"
if ($sha -ne "51c33f81b72ce2c88bf978f957133ac21085ffcb52597119804bbb621d07e485") { Log "FATAL: source tarball sha"; exit 1 }
$VKV = "1.4.357.0"; $VK = "$W\VulkanSDK\$VKV"
& curl.exe -fL --retry 5 -s -S -o "$W\vksdk.exe" "https://sdk.lunarg.com/sdk/download/$VKV/windows/vulkansdk-windows-X64-$VKV.exe"
Log "vulkan sdk installer rc=$LASTEXITCODE size $((Get-Item "$W\vksdk.exe").Length)"
$t0 = Get-Date
$vkp = Start-Process -FilePath "$W\vksdk.exe" -ArgumentList @("--root", $VK, "--accept-licenses", "--default-answer", "--confirm-command", "install") -Wait -PassThru -NoNewWindow
Log "vulkan sdk install rc=$($vkp.ExitCode) in $([int]((Get-Date) - $t0).TotalSeconds) s; glslc=$(Test-Path "$VK\Bin\glslc.exe")"
if (-not (Test-Path "$VK\Bin\glslc.exe")) { Log "FATAL: no glslc"; exit 1 }
$env:VULKAN_SDK = $VK; $env:PATH = "$VK\Bin;$env:PATH"
$vsp = (& "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath)
$vc = "$vsp\VC\Auxiliary\Build\vcvars64.bat"
Log "vcvars $vc exists=$(Test-Path $vc)"
cmd /c "`"$vc`" >nul 2>&1 && set" | ForEach-Object { if ($_ -match '^([^=]+)=(.*)$') { [Environment]::SetEnvironmentVariable($matches[1], $matches[2]) } }
$S = "$W\src_$Label"
New-Item -ItemType Directory -Force -Path $S | Out-Null
& $env:AMD_CI_PY -c "import tarfile,sys; tarfile.open(sys.argv[1]).extractall(sys.argv[2])" $SRC $S
Log "source unpacked: $(Test-Path "$S\CMakeLists.txt")"
if ($Patch) {
  $ph = (Get-FileHash -Algorithm SHA256 "$K\$Patch").Hash.ToLower(); Log "patch $Patch sha256 $ph"
  Push-Location $S; & git apply --whitespace=nowarn "$K\$Patch" *> "$I\apply.log"; $arc = $LASTEXITCODE; Pop-Location
  Log "git apply rc=$arc $((Get-Content "$I\apply.log") -join ' | ')"
  if ($arc -ne 0) { Log "FATAL: patch"; exit 2 }
}
Push-Location $S; & git apply --whitespace=nowarn "$K\msvc_atomic_shim.patch" *> "$I\apply_shim.log"; $shrc = $LASTEXITCODE; Pop-Location
Log "msvc atomic shim (expert-pool.cpp has GCC __atomic builtins; release builds the CPU side with clang) rc=$shrc"
if ($shrc -ne 0) { Log "FATAL: shim"; exit 2 }
cmake -S $S -B "$S\build" -G Ninja -DCMAKE_BUILD_TYPE=Release -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_UI=OFF `
  -DGGML_VULKAN=ON -DGGML_NATIVE=OFF -DGGML_BACKEND_DL=ON -DGGML_CPU_ALL_VARIANTS=ON -DBUILD_SHARED_LIBS=ON -DGGML_RPC=OFF `
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_CURL=OFF -DLLAMA_BUILD_NUMBER=13171 *> "$I\configure.log"
if ($LASTEXITCODE -ne 0) { Get-Content "$I\configure.log" -Tail 40 | ForEach-Object { Log "  $_" }; Log "FATAL: configure"; exit 3 }
$tb = Get-Date
cmake --build "$S\build" -j 32 -- -k 0 *> "$I\build.log"
$brc = $LASTEXITCODE
Log "build rc=$brc $([int]((Get-Date) - $tb).TotalSeconds) s"
Get-Content "$I\build.log" | Select-String -Pattern "FAILED:|error C|error:" | Select-Object -First 30 | ForEach-Object { Log "  $_" }
if (-not (Test-Path "$S\build\bin\llama-server.exe")) { Log "FATAL: no llama-server.exe"; exit 4 }
Copy-Item "$S\build\bin\*.exe" "$OUTD\" -Force
Copy-Item "$S\build\bin\*.dll" "$OUTD\" -Force
Get-ChildItem $OUTD | ForEach-Object { "$($_.Name) $($_.Length)" } | Set-Content -Encoding utf8 "$I\pack_ls.txt"
Log "version: $((& "$OUTD\llama-server.exe" --version 2>&1) -join ' | ')"
# leave nothing behind outside the job dir: purge the SDK's maintenance registration
if (Test-Path "$VK\maintenancetool.exe") { $m = Start-Process -FilePath "$VK\maintenancetool.exe" -ArgumentList @("--accept-licenses", "--default-answer", "--confirm-command", "purge") -Wait -PassThru -NoNewWindow; Log "sdk purge rc=$($m.ExitCode)" }
Log "packed $((Get-ChildItem $OUTD).Count) files; total $([int]((Get-Date) - $t00).TotalSeconds) s"
Log "=== BUILD DONE rc=$brc ==="
exit 0
