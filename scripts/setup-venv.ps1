[CmdletBinding()]
param(
    [switch]$Dev,
    [string]$Python = $env:BOOKVOICE_PYTHON,
    [string]$Venv = $env:BOOKVOICE_VENV
)

$ErrorActionPreference = "Stop"
$ProjectDir = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
if (-not $Venv) {
    $Venv = Join-Path $ProjectDir ".venv"
}

function Find-Python {
    if ($Python) {
        return @{ Command = $Python; Prefix = @() }
    }
    foreach ($Name in @("python3.13", "python3.12", "python3.11", "python")) {
        if (Get-Command $Name -ErrorAction SilentlyContinue) {
            return @{ Command = $Name; Prefix = @() }
        }
    }
    if (Get-Command "py" -ErrorAction SilentlyContinue) {
        foreach ($Version in @("-3.13", "-3.12", "-3.11")) {
            & py $Version -c "import sys" 2>$null
            if ($LASTEXITCODE -eq 0) {
                return @{ Command = "py"; Prefix = @($Version) }
            }
        }
    }
    throw "BookVoice requires Python 3.11 or newer. Install Python from python.org and retry."
}

$PythonSpec = Find-Python
& $PythonSpec.Command @($PythonSpec.Prefix) -c "import sys; raise SystemExit(sys.version_info < (3, 11))"
if ($LASTEXITCODE -ne 0) {
    throw "BookVoice requires Python 3.11 or newer."
}

$VenvPython = Join-Path $Venv "Scripts\python.exe"
if (-not (Test-Path $VenvPython)) {
    & $PythonSpec.Command @($PythonSpec.Prefix) -m venv $Venv
    if ($LASTEXITCODE -ne 0) { throw "Failed to create the virtual environment." }
}

& $VenvPython -m pip install --upgrade pip setuptools wheel
if ($Dev) {
    & $VenvPython -m pip install --editable "$ProjectDir[dev]"
} else {
    & $VenvPython -m pip install --editable $ProjectDir
}
if ($LASTEXITCODE -ne 0) { throw "Failed to install BookVoice." }

$BookVoice = Join-Path $Venv "Scripts\bookvoice.exe"
Write-Host ""
Write-Host "BookVoice environment is ready: $Venv"
Write-Host "Start the WebUI with:"
Write-Host "  `"$BookVoice`" serve --data-dir `"$ProjectDir\data`""

if (-not (Get-Command ffmpeg -ErrorAction SilentlyContinue)) {
    Write-Warning "FFmpeg was not found. Install it for audio conversion and MP3 export (for example: winget install Gyan.FFmpeg)."
}
