# Runs install.ps1's real retry loop with real uv against a uv cache whose cached
# WHEEL files are made unreadable in different ways, and prints one RESULT line per case.
param([string]$InstallPs1, [string]$Side)
$ErrorActionPreference = "Stop"
$installPath = (Resolve-Path $InstallPs1).Path
$tokens = $null; $errors = $null
$ast = [System.Management.Automation.Language.Parser]::ParseFile($installPath, [ref]$tokens, [ref]$errors)
if ($errors) { throw "install.ps1 has parse errors" }
foreach ($name in 'Redact-InstallOutput', 'Invoke-InstallCommand', 'Invoke-InstallMirrorRetry', 'Repair-UvDamagedWheels', 'Invoke-InstallCommandRetry') {
    $fn = $ast.FindAll({ param($n) $n -is [System.Management.Automation.Language.FunctionDefinitionAst] -and $n.Name -eq $name }, $true)
    if (-not $fn) { throw "missing $name" }
    Invoke-Expression $fn[0].Extent.Text
}
function Write-UvDownloadMarker { param($Line) }
function Clear-TauriInstallError { param($Message) }
function Write-TauriLog { param($Kind, $Message) }
function Write-StudioLine { param($Text, $ForegroundColor) }
$script:Substeps = [System.Collections.Generic.List[string]]::new()
function substep { param($Message, $Color) $script:Substeps.Add($Message) }
$script:InstallTorchMirror = $null
$script:UnslothVerbose = $false
$script:UvExe = 'uv'
$env:_UNSLOTH_MIRROR_SPARE = $null
$env:UNSLOTH_INSTALL_RETRY_DELAY = '0'
$env:UNSLOTH_INSTALL_RETRIES = '3'
$psv = "$($PSVersionTable.PSVersion.Major).$($PSVersionTable.PSVersion.Minor)"
$sid = [System.Security.Principal.WindowsIdentity]::GetCurrent().User.Value
$maker = @'
import os, sys, zipfile
os.makedirs(sys.argv[1])
for name in sys.argv[2:]:
    di = f"{name}-1.0.dist-info"
    files = {f"{name}/__init__.py": "", f"{di}/METADATA": f"Metadata-Version: 2.1\nName: {name}\nVersion: 1.0\n",
             f"{di}/WHEEL": "Wheel-Version: 1.0\nGenerator: t\nRoot-Is-Purelib: true\nTag: py3-none-any\n"}
    files[f"{di}/RECORD"] = "".join(f"{p},,\n" for p in files) + f"{di}/RECORD,,\n"
    with zipfile.ZipFile(os.path.join(sys.argv[1], f"{name}-1.0-py3-none-any.whl"), "w") as z:
        for p, c in files.items():
            z.writestr(p, c)
'@

function Invoke-Native([scriptblock]$Block) {
    $prev = $ErrorActionPreference; $ErrorActionPreference = "Continue"
    try { $out = (& $Block 2>&1 | ForEach-Object { "$_" }) -join "`n"; return @($LASTEXITCODE, $out) } finally { $ErrorActionPreference = $prev }
}

function Run-Case([string]$Case) {
    $work = Join-Path $env:RUNNER_TEMP ("uvprobe-" + [guid]::NewGuid().ToString("N"))
    New-Item -ItemType Directory -Path $work | Out-Null
    $handles = [System.Collections.Generic.List[object]]::new()
    try {
        $wheelsDir = Join-Path $work "wheels"
        $makerPath = Join-Path $work "make_wheels.py"
        [System.IO.File]::WriteAllText($makerPath, $maker)
        & python $makerPath $wheelsDir alpha_pkg beta_pkg
        $env:UV_CACHE_DIR = Join-Path $work "cache"
        $py1 = Join-Path $work "v1\Scripts\python.exe"
        $py2 = Join-Path $work "v2\Scripts\python.exe"
        $null = Invoke-Native { uv venv -q (Join-Path $work "v1") }
        $null = Invoke-Native { uv venv -q (Join-Path $work "v2") }
        $null = Invoke-Native { uv pip install -q --python $py1 --no-index --find-links $wheelsDir alpha_pkg beta_pkg }
        $wheelFiles = @(Get-ChildItem -Path (Join-Path $env:UV_CACHE_DIR "archive-v0") -Recurse -File -Filter WHEEL | Where-Object { $_.Directory.Name -like '*.dist-info' })
        foreach ($f in $wheelFiles) {
            switch ($Case) {
                'healthy' { }
                'deny-read' { icacls $f.FullName /deny "*${sid}:(R)" | Out-Null }
                'deny-read-and-delete' { icacls $f.FullName /deny "*${sid}:(R,D)" | Out-Null; icacls $f.Directory.FullName /deny "*${sid}:(DC)" | Out-Null }
                'locked-by-other-handle' { $handles.Add([System.IO.File]::Open($f.FullName, 'Open', 'Read', 'None')) }
            }
        }
        $plain = Invoke-Native { uv pip install --python $py2 --no-index --find-links $wheelsDir alpha_pkg beta_pkg }
        $cause = (@($plain[1] -split "`n" | Where-Object { $_ -match '^\s*(cause|Caused by):' }) | Select-Object -First 1)
        if (-not $cause) { $cause = '-' }
        $script:Substeps.Clear()
        $code = Invoke-InstallCommandRetry -Label "install unsloth" { & $script:UvExe pip install --python $py2 --no-index --find-links $wheelsDir alpha_pkg beta_pkg }
        $cleans = @($script:Substeps | Where-Object { $_ -like 'clearing damaged uv cache entries*' }).Count
        $retries = @($script:Substeps | Where-Object { $_ -like 'retrying*' }).Count
        $imp = Invoke-Native { & $py2 -c "import alpha_pkg, beta_pkg" }
        $left = @(Get-ChildItem -Path (Join-Path $env:UV_CACHE_DIR "archive-v0") -Recurse -File -Filter WHEEL -ErrorAction SilentlyContinue).Count
        $import = if ($imp[0] -eq 0) { 'ok' } else { 'fail' }
        Write-Host ("RESULT|{0}|ps{1}|{2}|plain_exit={3}|loop_exit={4}|cleans={5}|retries={6}|import={7}|cached_WHEEL_left={8}|cause={9}" -f $Side, $psv, $Case, $plain[0], $code, $cleans, $retries, $import, $left, $cause.Trim())
        if ($code -ne 0) { Write-Host "  last output:"; Write-Host $script:LastInstallOutput }
    } finally {
        foreach ($h in $handles) { $h.Dispose() }
        $null = Invoke-Native { icacls $work /reset /T /C /Q }
        Remove-Item -LiteralPath $work -Recurse -Force -ErrorAction SilentlyContinue
    }
}

foreach ($c in 'healthy', 'deny-read', 'deny-read-and-delete', 'locked-by-other-handle') { Run-Case $c }
