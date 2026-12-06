param(
    [int]$Port = 8501,
    [string]$BindAddress = "0.0.0.0"
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$Python = "C:\Users\lenovo\.dsh\dsh-runtimes\dsh-primary-runtime\dependencies\python\python.exe"
if (-not (Test-Path $Python)) {
    throw "Python not found: $Python. Update deploy/start_streamlit.ps1."
}

$listener = Get-NetTCPConnection -State Listen -LocalPort $Port -ErrorAction SilentlyContinue
if ($listener) {
    Write-Host "CES Pro is already listening on port $Port (PID $($listener.OwningProcess))."
    exit 0
}

$LogDir = Join-Path $Root "results\logs"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
$OutLog = Join-Path $LogDir "streamlit.out.log"
$ErrLog = Join-Path $LogDir "streamlit.err.log"
$PidFile = Join-Path $LogDir "ces_streamlit.pid"

$Args = @(
    "-m", "streamlit", "run", "app.py",
    "--server.address", $BindAddress,
    "--server.port", "$Port",
    "--server.headless", "true",
    "--browser.gatherUsageStats", "false"
)
$Proc = Start-Process -FilePath $Python -ArgumentList $Args -WorkingDirectory $Root `
    -WindowStyle Hidden -RedirectStandardOutput $OutLog -RedirectStandardError $ErrLog -PassThru
$Proc.Id | Set-Content -Encoding ascii $PidFile
Start-Sleep -Seconds 5

Write-Host "CES Pro started. PID=$($Proc.Id)  bind=${BindAddress}:${Port}"
Write-Host "Local:  http://127.0.0.1:$Port"
$lan = Get-NetIPAddress -AddressFamily IPv4 -ErrorAction SilentlyContinue |
    Where-Object { $_.IPAddress -notlike "127.*" -and $_.IPAddress -notlike "169.254.*" } |
    Select-Object -First 1 -ExpandProperty IPAddress
if ($lan) {
    Write-Host "LAN:    http://${lan}:$Port"
}
Write-Host "Logs:   $OutLog"
Write-Host "        $ErrLog"
if (-not $env:CES_ACCESS_PASSWORD) {
    Write-Host "WARNING: CES_ACCESS_PASSWORD is not set. Do not expose this port publicly without a password." -ForegroundColor Yellow
}
