[CmdletBinding()]
param()

$ErrorActionPreference = 'Stop'
Push-Location -LiteralPath $PSScriptRoot
try {
    uv sync --locked --all-extras --all-groups
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    uv run --no-sync python -c "import sys, sysconfig; sys.exit(0 if sys.version_info[:2] == (3, 14) and sysconfig.get_platform() == 'win-amd64' and not sysconfig.get_config_var('Py_GIL_DISABLED') else 'Expected standard-GIL Windows x64 Python 3.14')"
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    uv run --no-sync uv pip check
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    uv run --no-sync winml --help
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
} finally {
    Pop-Location
}