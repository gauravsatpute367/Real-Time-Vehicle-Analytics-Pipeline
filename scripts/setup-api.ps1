$ErrorActionPreference = "Stop"

$projectRoot = Split-Path -Parent $PSScriptRoot
Push-Location $projectRoot
try {
    $python = "python"
    $venvPython = Join-Path $projectRoot ".venv\Scripts\python.exe"
    if (Test-Path $venvPython) {
        $python = $venvPython
    }

    & $python -m pip install -r "api\requirements.txt"
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to install API requirements"
    }

    if ($env:OS -eq "Windows_NT") {
        & $python -m pip install --force-reinstall --no-deps "onnxruntime-directml==1.24.4"
        if ($LASTEXITCODE -ne 0) {
            throw "Failed to restore the DirectML runtime after installing OCR dependencies"
        }
    }
}
finally {
    Pop-Location
}
