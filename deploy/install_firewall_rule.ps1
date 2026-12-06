# Run this script in an elevated PowerShell ("Run as Administrator").
# It only opens TCP 8501 inbound for LAN access. Do not use this for a
# direct public-IP deployment; use the Cloudflare tunnel or a reverse proxy.

$ErrorActionPreference = "Stop"
$identity = [Security.Principal.WindowsIdentity]::GetCurrent()
$principal = New-Object Security.Principal.WindowsPrincipal($identity)
if (-not $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
    throw "Administrator rights are required. Right-click PowerShell -> Run as Administrator."
}

$name = "CES Pro Streamlit 8501"
$existing = Get-NetFirewallRule -DisplayName $name -ErrorAction SilentlyContinue
if (-not $existing) {
    New-NetFirewallRule -DisplayName $name -Direction Inbound -Action Allow `
        -Protocol TCP -LocalPort 8501 -Profile Any `
        -Description "Allow CES Pro Streamlit access from another computer" | Out-Null
}
Write-Host "Firewall rule '$name' is active for TCP 8501."
