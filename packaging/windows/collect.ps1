# Makes dist\windows\JeuVoice from the release exe and the pinned resources.
#
#   powershell -ExecutionPolicy Bypass -File packaging\windows\collect.ps1
#
# The voice runs in the app since Phase 5, so the bundle ships no Python, no uv and
# no lock file. The script never touches Documents\JeuVoice or the app data folder.

[CmdletBinding()]
param(
    # Where the bundle goes. Keep the folder name; the app looks next to itself.
    [string]$OutDir,
    # Skip `cargo build --release` when the exe is already fresh.
    [switch]$SkipBuild,
    # The CUDA 13.4 toolkit (the release exe links cublas64_13.dll).
    [string]$CudaPath = $env:CUDA_PATH,
    # The repo root.
    [string]$Repo
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

# $PSScriptRoot is empty in param defaults on Windows PowerShell 5.1.
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
if (-not $OutDir) { $OutDir = Join-Path $here '..\..\dist\windows\JeuVoice' }
if (-not $Repo) { $Repo = (Resolve-Path (Join-Path $here '..\..')).Path }

# The CUDA DLLs the voice loads at run time (dumpbin /dependents does not name them:
# `libloading` opens them on the first GPU use). cublas64_13.dll loads cublasLt64_13.dll.
# Both are on the CUDA EULA redistributable list.
$CudaDlls = @('cublas64_13.dll', 'cublasLt64_13.dll')
# The Visual C++ runtime the exe imports; copied from the VS redist folder.
$CrtDlls = @('msvcp140.dll', 'vcruntime140.dll', 'vcruntime140_1.dll')

function Assert-File([string]$Path, [string]$What) {
    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) {
        throw "$What is missing: $Path"
    }
}

Write-Host "JeuVoice Windows bundle -> $OutDir"

$exe = Join-Path $Repo 'target\release\jeuvoice-app.exe'
if (-not $SkipBuild) {
    # The oxide command, so the PTX of the Rust GPU kernels goes into the exe. The app then
    # transcribes with CudaWhisper, and whisper.cpp on the CPU is the fallback.
    & (Join-Path $Repo 'scripts\cargo.cmd') oxide build -- -p jeuvoice-app --release --features cuda-kernels
    if ($LASTEXITCODE -ne 0) { throw 'cargo build failed' }
}
Assert-File $exe 'the release exe (run the build without -SkipBuild)'

# A clean bundle: never copy over an old one, so removed files do not linger.
if (Test-Path -LiteralPath $OutDir) {
    Remove-Item -LiteralPath $OutDir -Recurse -Force
}
New-Item -ItemType Directory -Path $OutDir -Force | Out-Null

Copy-Item -LiteralPath $exe -Destination $OutDir

# CUDA: only the two DLLs in the exe's import table. CUDA 13 keeps x64 DLLs in
# bin\x64; older toolkits use bin.
if (-not $CudaPath) {
    $CudaPath = 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4'
}
$cudaBin = Join-Path $CudaPath 'bin\x64'
if (-not (Test-Path -LiteralPath $cudaBin -PathType Container)) {
    $cudaBin = Join-Path $CudaPath 'bin'
}
foreach ($dll in $CudaDlls) {
    $src = Join-Path $cudaBin $dll
    Assert-File $src "CUDA $dll (install the CUDA 13.4 toolkit or pass -CudaPath)"
    Copy-Item -LiteralPath $src -Destination $OutDir
}

# Visual C++ runtime, from the newest MSVC redist on this machine.
$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
Assert-File $vswhere 'vswhere.exe (install Visual Studio with the C++ tools)'
$vs = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $vs) { throw 'Visual Studio with the C++ tools was not found.' }
$crt = Get-ChildItem (Join-Path $vs 'VC\Redist\MSVC\*\x64\Microsoft.VC*.CRT') -Directory |
    Sort-Object FullName -Descending |
    Select-Object -First 1
if (-not $crt) { throw "The Visual C++ redist folder is missing under $vs" }
foreach ($dll in $CrtDlls) {
    $src = Join-Path $crt.FullName $dll
    Assert-File $src "the Visual C++ runtime $dll"
    Copy-Item -LiteralPath $src -Destination $OutDir
}

# Engine source without the dev venv, caches and tests. A machine that made a Python
# env with an earlier version keeps it, and the Python engine stays the fallback. The
# dev venv and the tests never leak into the bundle. robocopy skips the venv instead of
# copying and deleting it.
$engineSrc = Join-Path $Repo 'engine'
$engineOut = Join-Path $OutDir 'engine'
$null = robocopy $engineSrc $engineOut /E /XD .venv __pycache__ .pytest_cache .mypy_cache tests /NFL /NDL /NJH /NJS
if ($LASTEXITCODE -ge 8) { throw "robocopy failed with exit code $LASTEXITCODE" }

# Presets, recipes and the Kaggle template.
Copy-Item -LiteralPath (Join-Path $Repo 'assets') -Destination (Join-Path $OutDir 'assets') -Recurse

$required = @(
    'jeuvoice-app.exe',
    'cublas64_13.dll',
    'cublasLt64_13.dll',
    'engine\jeuvoice_engine\__main__.py',
    'engine\overrides.txt',
    'assets\presets',
    'assets\recipes'
)
foreach ($rel in $required) {
    $p = Join-Path $OutDir $rel
    if (-not (Test-Path -LiteralPath $p)) { throw "the bundle is incomplete: $rel is missing" }
}
foreach ($gone in @('python-3.12.16-20261110.tar.gz', 'uv.exe', 'requirements-win-cu126.txt')) {
    if (Test-Path -LiteralPath (Join-Path $OutDir $gone)) { throw "the bundle still ships $gone" }
}
if (Test-Path -LiteralPath (Join-Path $engineOut '.venv')) { throw 'the dev venv leaked into the bundle' }
if (Test-Path -LiteralPath (Join-Path $engineOut 'tests')) { throw 'the engine tests leaked into the bundle' }

$size = (Get-ChildItem -LiteralPath $OutDir -Recurse -File | Measure-Object -Property Length -Sum).Sum
Write-Host ("Bundle ready: {0} ({1:N0} MB)" -f $OutDir, ($size / 1MB))
Write-Host 'Test: copy the folder to a path with spaces and Turkish letters and start jeuvoice-app.exe.'
