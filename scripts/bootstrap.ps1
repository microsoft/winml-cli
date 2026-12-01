# Bootstrap the Windows development environment with the supported x64 interpreter.
[CmdletBinding()]
param()
$ErrorActionPreference = 'Stop'
$repoRoot = Split-Path -Parent $PSScriptRoot
Push-Location $repoRoot
try {
    Get-Command uv -ErrorAction Stop | Out-Null
    $python = 'cpython-3.14-windows-x86_64-none'
    & uv python install $python
    if ($LASTEXITCODE -ne 0) { throw 'Python installation failed.' }
    & uv sync --locked --python $python --all-extras --all-groups
    if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed.' }
    & uv run --no-sync pre-commit install
    if ($LASTEXITCODE -ne 0) { throw 'Hook installation failed.' }
    & uv run --no-sync winml --help
    if ($LASTEXITCODE -ne 0) { throw 'CLI startup verification failed.' }
} finally { Pop-Location }
