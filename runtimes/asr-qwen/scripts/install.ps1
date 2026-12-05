<#
.SYNOPSIS
  Install the asr-qwen runtime into its own dedicated venv (Windows).

.PARAMETER Cuda
    PyTorch 2.8 CUDA wheel tag (default: cu128).

.PARAMETER InstallDir
  Optional explicit install directory.
#>
[CmdletBinding()]
param(
    [ValidateSet("cu126", "cu128", "cu129")]
    [string]$Cuda = $(if ($env:CUDA_TAG) { $env:CUDA_TAG } else { "cu128" }),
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

if ([string]::IsNullOrWhiteSpace($InstallDir)) {
    $InstallDir = Join-Path $RuntimesRoot "asr-qwen\cuda"
}

$PackageRoot     = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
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

$PythonBin = if ($env:PYTHON_BIN) { $env:PYTHON_BIN } else { "python" }
& $PythonBin -c "import sys; raise SystemExit(0 if (3, 10) <= sys.version_info[:2] < (3, 14) else 1)"
if ($LASTEXITCODE -ne 0) {
    throw "asr-qwen requires Python 3.10 through 3.13"
}
Invoke-Python $PythonBin -m venv $VenvDir

$VenvPy = Join-Path $VenvDir "Scripts\python.exe"
Invoke-Python $VenvPy -m pip install --upgrade pip wheel

Invoke-Python $VenvPy -m pip install --index-url "https://download.pytorch.org/whl/$Cuda" "torch==2.8.*"
Invoke-Python $VenvPy -m pip install $PackageRoot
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
"$VenvPy" -m modoforge_asr_qwen_runtime $Subcommand %*
"@
    Set-Content -Path $LauncherPath -Value $Content -Encoding ASCII
}

Write-Launcher -Name "transcribe"      -Subcommand "transcribe"
Write-Launcher -Name "align"           -Subcommand "align"
Write-Launcher -Name "doctor"          -Subcommand "doctor"
Write-Launcher -Name "models-pull"     -Subcommand "models pull"
Write-Launcher -Name "models-prefetch" -Subcommand "models prefetch"

$ManifestObj = [ordered]@{
    package       = "modoforge-asr-qwen-runtime"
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
Invoke-Python $VenvPy -m modoforge_asr_qwen_runtime manifest install --input $Manifest --output $Manifest

Write-Host "installed asr-qwen runtime at $InstallDir"
Write-Host "  venv:     $VenvDir"
Write-Host "  bin:      $BinDir"
Write-Host "  models:   $AsrModelsDir"
Write-Host "  manifest: $Manifest"
