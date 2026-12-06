param(
    [int]$Port = 8501,
    [string]$Cloudflared = "$env:LOCALAPPDATA\CESPro\cloudflared.exe"
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$LogDir = Join-Path $Root "results\logs"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null

# Make sure the local app is running.
& (Join-Path $PSScriptRoot "start_streamlit.ps1") -Port $Port
Start-Sleep -Seconds 2

if (-not (Test-Path $Cloudflared)) {
    $cmd = Get-Command cloudflared -ErrorAction SilentlyContinue
    if ($cmd) { $Cloudflared = $cmd.Source } else { throw "cloudflared not found. See deploy/README.md." }
}

$OutLog = Join-Path $LogDir "cloudflared.out.log"
$ErrLog = Join-Path $LogDir "cloudflared.err.log"
$PidFile = Join-Path $LogDir "cloudflared.pid"
$Args = @(
    "tunnel", "--url", "http://127.0.0.1:$Port",
    "--no-autoupdate", "--protocol", "http2"
)
$Proc = Start-Process -FilePath $Cloudflared -ArgumentList $Args -WorkingDirectory $Root `
    -WindowStyle Hidden -RedirectStandardOutput $OutLog -RedirectStandardError $ErrLog -PassThru
$Proc.Id | Set-Content -Encoding ascii $PidFile
Write-Host "cloudflared started. PID=$($Proc.Id); waiting for a public URL..."
Write-Host "Logs: $ErrLog"

$url = $null
for ($i = 0; $i -lt 90; $i++) {
    Start-Sleep -Seconds 1
    if (Test-Path $ErrLog) {
        $m = Select-String -Path $ErrLog -Pattern 'https://[a-z0-9-]+\.trycloudflare\.com' -AllMatches |
            Select-Object -First 1
        if ($m) { $url = $m.Matches[0].Value; break }
    }
}
if (-not $url) {
    throw "Timed out waiting for trycloudflare URL. Check $ErrLog."
}
$url | Set-Content -Encoding ascii (Join-Path $LogDir "public_url.txt")
Write-Host ""
Write-Host "PUBLIC URL: $url" -ForegroundColor Green
Write-Host "This is an ephemeral Quick Tunnel. It stops when cloudflared stops and the URL changes on restart."
Write-Host "The URL is also saved to results/logs/public_url.txt."
