<#
.SYNOPSIS
  Install the asr-qwen runtime into its own dedicated venv (Windows).

.PARAMETER Cuda
    CUDA wheel tag. The default and allowed tags come from pyproject.toml.

.PARAMETER InstallDir
  Optional explicit install directory.
#>
[CmdletBinding()]
param(
    [string]$Cuda = $env:CUDA_TAG,
    [string]$InstallDir
)

$ErrorActionPreference = "Stop"

function Resolve-Path-Default {
    param([string]$Value, [string]$Fallback)
    if ([string]::IsNullOrWhiteSpace($Value)) { return $Fallback }
    return $Value
}

function Invoke-Python {
    param(
        [string]$Executable,
        [Parameter(ValueFromRemainingArguments = $true)]
        [string[]]$Arguments
    )
    & $Executable @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "$Executable failed with exit code $LASTEXITCODE"
    }
}

$ModoforgeHome  = Resolve-Path-Default $env:MODOFORGE_HOME (Join-Path $HOME ".modoforge")
$RuntimesRoot   = Resolve-Path-Default $env:MODOFORGE_RUNTIMES_DIR (Join-Path $ModoforgeHome "runtimes")
$ModelsRoot     = Resolve-Path-Default $env:MODOFORGE_MODELS_DIR  (Join-Path $ModoforgeHome "models")

$RuntimeDir = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$RuntimeCommonDir = (Resolve-Path (Join-Path $RuntimeDir "../../runtime-common")).Path
$ConfigScript = Join-Path $RuntimeCommonDir "scripts/runtime_config.py"
$ConfigArgs = @($ConfigScript, "json", (Join-Path $RuntimeDir "pyproject.toml"), "--profile", "cuda")
if ($Cuda) { $ConfigArgs += @("--cuda-tag", $Cuda) }

$PythonBin = if ($env:PYTHON_BIN) { $env:PYTHON_BIN } else { "python" }
$HasTomllib = $false
if (Get-Command $PythonBin -ErrorAction SilentlyContinue) {
    & $PythonBin -c "import importlib.util, sys; sys.exit(importlib.util.find_spec('tomllib') is None)"
    $HasTomllib = $LASTEXITCODE -eq 0
}
if ($HasTomllib) {
    $RuntimeConfig = Invoke-Python $PythonBin @ConfigArgs | ConvertFrom-Json
}
elseif (Get-Command uv -ErrorAction SilentlyContinue) {
    $RuntimeConfig = Invoke-Python uv run --no-project --python 3.12 @ConfigArgs | ConvertFrom-Json
}
else {
    throw "Reading pyproject.toml requires Python 3.11 or newer, or uv."
}
$Cuda = $RuntimeConfig.'cuda-tag'
$TorchPins = $RuntimeConfig.'pytorch-pins'
$PythonMinimum = $RuntimeConfig.'python-min'
$PythonMaximum = $RuntimeConfig.'python-max-exclusive'
$PythonCheck = "import sys; minor = sys.version_info[:2]; parse = lambda v: tuple(map(int, v.split('.'))); sys.exit(not (minor >= parse(sys.argv[1]) and (sys.argv[2] == '-' or minor < parse(sys.argv[2]))))"
if (-not $PythonMaximum) { $PythonMaximum = "-" }
if (-not $env:PYTHON_BIN -and (Get-Command uv -ErrorAction SilentlyContinue)) {
    $DefaultPython = Resolve-Path-Default $env:UV_PYTHON_VERSION $RuntimeConfig.'default-python'
    if (-not (Get-Command $PythonBin -ErrorAction SilentlyContinue)) {
        Invoke-Python uv python install $DefaultPython
        $PythonBin = Invoke-Python uv python find --no-project $DefaultPython
    }
}
Invoke-Python $PythonBin -c $PythonCheck $PythonMinimum $PythonMaximum
if ([string]::IsNullOrWhiteSpace($InstallDir)) {
    $InstallDir = Join-Path $RuntimesRoot "$($RuntimeConfig.runtime)\cuda"
}

$VenvDir         = Join-Path $InstallDir ".venv"
$BinDir          = Join-Path $InstallDir "bin"
$Manifest        = Join-Path $InstallDir "manifest.json"
$AsrModelsDir    = Join-Path $ModelsRoot "asr"
$CacheDir        = Join-Path $AsrModelsDir "_cache"
$HuggingFaceDir  = Join-Path $CacheDir "huggingface"
$TorchDir        = Join-Path $CacheDir "torch"

foreach ($p in @(
    $InstallDir, $BinDir,
    (Join-Path $HuggingFaceDir "hub"),
    $TorchDir,
    $CacheDir
)) {
    [System.IO.Directory]::CreateDirectory($p) | Out-Null
}

Invoke-Python $PythonBin -m venv $VenvDir

$VenvPy = Join-Path $VenvDir "Scripts\python.exe"
Invoke-Python $VenvPy -c $PythonCheck $PythonMinimum $PythonMaximum
Invoke-Python $VenvPy -m pip install --upgrade pip wheel

Invoke-Python $VenvPy -m pip install --index-url "https://download.pytorch.org/whl/$Cuda" @TorchPins
Invoke-Python $VenvPy -m pip install $RuntimeCommonDir $RuntimeDir @TorchPins
Invoke-Python $VenvPy -m pip check

function Write-Launcher {
    param([string]$Name, [string]$Subcommand)
    $LauncherPath = Join-Path $BinDir "$Name.cmd"
    $Content = @"
@echo off
setlocal
set MODOFORGE_ASR_QWEN_HOME=$InstallDir
set MODOFORGE_HOME=$ModoforgeHome
set MODOFORGE_MODELS_DIR=$ModelsRoot
set XDG_CACHE_HOME=$CacheDir
set TORCH_HOME=$TorchDir
set HF_HOME=$HuggingFaceDir
set HF_HUB_CACHE=$HuggingFaceDir\hub
set HUGGINGFACE_HUB_CACHE=$HuggingFaceDir\hub
"$VenvPy" -m $($RuntimeConfig.module) $Subcommand %*
"@
    Set-Content -Path $LauncherPath -Value $Content -Encoding ASCII
}

Write-Launcher -Name "transcribe"      -Subcommand "transcribe"
Write-Launcher -Name "align"           -Subcommand "align"
Write-Launcher -Name "doctor"          -Subcommand "doctor"
Write-Launcher -Name "models-pull"     -Subcommand "models pull"
Write-Launcher -Name "models-prefetch" -Subcommand "models prefetch"

$ManifestObj = [ordered]@{
    package       = $RuntimeConfig.package
    profile       = "cuda"
    cudaTag       = $Cuda
    venv          = $VenvDir
    bin           = $BinDir
    modoforgeHome = $ModoforgeHome
    installDir    = $InstallDir
}
$ManifestObj | ConvertTo-Json | Set-Content -Path $Manifest -Encoding UTF8
$env:MODOFORGE_HOME = $ModoforgeHome
$env:MODOFORGE_MODELS_DIR = $ModelsRoot
Invoke-Python $VenvPy -m $($RuntimeConfig.module) manifest install --input $Manifest --output $Manifest

Write-Host "installed asr-qwen runtime at $InstallDir"
Write-Host "  venv:     $VenvDir"
Write-Host "  bin:      $BinDir"
Write-Host "  models:   $AsrModelsDir"
Write-Host "  manifest: $Manifest"
