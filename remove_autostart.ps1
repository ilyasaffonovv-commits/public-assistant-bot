# Removes the Startup shortcut created by install_autostart.ps1 (does not stop a running bot).
$lnkPath = Join-Path ([Environment]::GetFolderPath("Startup")) "Public Assistant Bot.lnk"
if (Test-Path $lnkPath) {
    Remove-Item $lnkPath
    Write-Host "Autostart removed."
} else {
    Write-Host "No autostart shortcut found."
}
