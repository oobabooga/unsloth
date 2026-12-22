# llama-server for Windows x64 from public ggml-org/llama.cpp b13559 + lay/pin.patch, with the VS 2022 Build Tools. The ggml libraries come from the public release.
param([string]$W, [string]$K)
$ErrorActionPreference = "Continue"
$SHA = "6a72ead8115d17ffe8d37bd32d49cd1135548f96"; $O = "$W\out"; $A = "$W\art"; New-Item -ItemType Directory -Force -Path $O, $A | Out-Null
$vsp = (& "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath)
$vc = "$vsp\VC\Auxiliary\Build\vcvars64.bat"; Write-Host "vcvars $vc $(Test-Path $vc)"
cmd /c "`"$vc`" >nul 2>&1 && set" | ForEach-Object { if ($_ -match '^([^=]+)=(.*)$') { [Environment]::SetEnvironmentVariable($matches[1], $matches[2]) } }
& git -c core.autocrlf=false clone -q --depth 1 --branch b13559 https://github.com/ggml-org/llama.cpp "$W\s" 2>&1 | Out-Null
$h = (& git -C "$W\s" rev-parse HEAD); Write-Host "source $h"; if ($h -ne $SHA) { exit 1 }
[IO.File]::WriteAllText("$W\pin.patch", [IO.File]::ReadAllText("$K\pin.patch").Replace("`r`n", "`n"))  # LF whatever the checkout did
& git -C "$W\s" -c core.autocrlf=false apply --whitespace=nowarn "$W\pin.patch"; if ($LASTEXITCODE -ne 0) { Write-Host "FATAL: patch"; exit 2 }
cmake -S "$W\s" -B "$W\b" -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DGGML_NATIVE=OFF -DGGML_BACKEND_DL=ON -DGGML_OPENMP=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_CURL=OFF -DLLAMA_BUILD_NUMBER=13559 -DLLAMA_BUILD_COMMIT=8e3eb58 *> "$O\configure.log"
if ($LASTEXITCODE -ne 0) { Get-Content "$O\configure.log" -Tail 30; exit 3 }
$t = Get-Date; cmake --build "$W\b" --target llama-server *> "$O\build.log"; $rc = $LASTEXITCODE; Write-Host "build rc=$rc $([int]((Get-Date) - $t).TotalSeconds) s"
if ($rc -ne 0) { Select-String -Path "$O\build.log" -Pattern "FAILED:|error C|error:" | Select-Object -First 20 | ForEach-Object { Write-Host $_.Line }; exit 4 }
foreach ($f in @("llama.dll", "llama-common.dll", "llama-server-impl.dll", "mtmd.dll", "llama-server.exe")) { Copy-Item "$W\b\bin\$f" "$A\"; if (-not (Test-Path "$A\$f")) { Write-Host "FATAL: no $f"; exit 5 } }
Get-ChildItem $A | ForEach-Object { Write-Host "$($_.Name) $($_.Length)" }
exit 0
