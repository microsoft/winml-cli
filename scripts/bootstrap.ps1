# Bootstrap the selected Windows environment without mixing architectures.
[CmdletBinding()]
param(
    [ValidateSet("x64", "arm64")]
    [string]$Architecture = "x64"
)
$ErrorActionPreference = 'Stop'
$repoRoot = Split-Path -Parent $PSScriptRoot
$projectRoot = $repoRoot
$python = "cpython-3.14-windows-x86_64-none"
$expectedPlatform = "win-amd64"
if ($Architecture -eq "arm64") {
    if ([System.Runtime.InteropServices.RuntimeInformation]::OSArchitecture -ne "Arm64") {
        throw "Native ARM64 setup requires Windows on Arm."
    }
    $projectRoot = Join-Path $repoRoot "_envs/arm64"
    $python = "cpython-3.13-windows-aarch64-none"
    $expectedPlatform = "win-arm64"
}
Push-Location $projectRoot
try {
    Get-Command uv -ErrorAction Stop | Out-Null
    & uv python install $python
    if ($LASTEXITCODE -ne 0) { throw 'Python installation failed.' }
    if ($Architecture -eq "arm64") {
        & uv sync --python $python --all-extras --all-groups
    } else {
        & uv sync --locked --python $python --all-extras --all-groups
    }
    if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed.' }
    & uv run --no-sync python -c "import sysconfig; assert sysconfig.get_platform() == '$expectedPlatform', sysconfig.get_platform()"
    if ($LASTEXITCODE -ne 0) { throw 'Interpreter architecture verification failed.' }
    & uv pip check --python .venv/Scripts/python.exe
    if ($LASTEXITCODE -ne 0) { throw 'Dependency consistency verification failed.' }
    if ($Architecture -eq "x64") {
        & uv run --no-sync pre-commit install
        if ($LASTEXITCODE -ne 0) { throw 'Hook installation failed.' }
    }
    & uv run --no-sync winml --help
    if ($LASTEXITCODE -ne 0) { throw 'CLI startup verification failed.' }
} finally { Pop-Location }
