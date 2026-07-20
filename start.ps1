$ErrorActionPreference = "Stop"
$python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $python)) {
    Write-Error "Virtual environment not found. Follow the installation steps in README.md."
}
& $python -m streamlit run (Join-Path $PSScriptRoot "app.py")
