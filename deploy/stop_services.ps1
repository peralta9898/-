$ErrorActionPreference = "SilentlyContinue"
$Root = Split-Path -Parent $PSScriptRoot
$LogDir = Join-Path $Root "results\logs"

foreach ($name in @("cloudflared", "ces_streamlit")) {
    $pidFile = Join-Path $LogDir "$name.pid"
    if (Test-Path $pidFile) {
        $processId = [int](Get-Content $pidFile | Select-Object -First 1)
        $proc = Get-Process -Id $processId -ErrorAction SilentlyContinue
        if ($proc) {
            Stop-Process -Id $processId -Force
            Write-Host "Stopped $name PID=$processId"
        }
        Remove-Item $pidFile -Force -ErrorAction SilentlyContinue
    }
}
