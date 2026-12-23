# Dot-source this file from PowerShell before running anything in this repository:
#   . .\tools\env.ps1
# It keeps every tool cache inside <repo>\artifacts\cache, so no shared cache on the machine is
# read or written, and activates the repository's own .venv.
# Machine-specific settings (for example $env:DUOS_DATA = "<data>") go in tools\env.local.ps1, which
# is not committed; it is dot-sourced at the end if it exists.

$DuosRepo = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$env:DUOS_REPO = $DuosRepo
if (-not $env:DUOS_ARTIFACTS) { $env:DUOS_ARTIFACTS = Join-Path $DuosRepo "artifacts" }
if (-not $env:DUOS_CACHE) { $env:DUOS_CACHE = Join-Path $env:DUOS_ARTIFACTS "cache" }

# Model weights and tool caches [USER 2026-12-02: HF_HOME and TORCH_HOME under artifacts/]
$env:HF_HOME = Join-Path $env:DUOS_CACHE "hf"
$env:TORCH_HOME = Join-Path $env:DUOS_CACHE "torch"
$env:HF_HUB_DISABLE_TELEMETRY = "1"
$env:PIP_CACHE_DIR = Join-Path $env:DUOS_CACHE "pip"
$env:PIP_CONFIG_FILE = "nul"          # os.devnull on Windows: pip loads no configuration files
$env:PIP_DISABLE_PIP_VERSION_CHECK = "1"
$env:MPLCONFIGDIR = Join-Path $env:DUOS_CACHE "matplotlib"
$env:IPYTHONDIR = Join-Path $env:DUOS_CACHE "ipython"
$env:JUPYTER_CONFIG_DIR = Join-Path $env:DUOS_CACHE "jupyter\config"
$env:JUPYTER_DATA_DIR = Join-Path $env:DUOS_CACHE "jupyter\data"
$env:JUPYTER_RUNTIME_DIR = Join-Path $env:DUOS_CACHE "jupyter\runtime"
$env:FVCORE_CACHE = Join-Path $env:DUOS_CACHE "fvcore"
$env:CUDA_CACHE_PATH = Join-Path $env:DUOS_CACHE "cuda"
$env:PYTHONNOUSERSITE = "1"
$env:TMP = Join-Path $env:DUOS_ARTIFACTS "tmp"
$env:TEMP = $env:TMP
foreach ($d in @($env:HF_HOME, $env:TORCH_HOME, $env:PIP_CACHE_DIR, $env:MPLCONFIGDIR, $env:IPYTHONDIR,
                 $env:JUPYTER_CONFIG_DIR, $env:JUPYTER_DATA_DIR, $env:JUPYTER_RUNTIME_DIR,
                 $env:FVCORE_CACHE, $env:CUDA_CACHE_PATH, $env:TMP)) {
    New-Item -ItemType Directory -Force -Path $d | Out-Null
}

$activate = Join-Path $DuosRepo ".venv\Scripts\Activate.ps1"
if (Test-Path $activate) { . $activate }

$local = Join-Path $DuosRepo "tools\env.local.ps1"
if (Test-Path $local) { . $local }
