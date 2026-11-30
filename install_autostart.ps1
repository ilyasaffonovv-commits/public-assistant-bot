# Adds a Startup-folder shortcut that runs run.bat in a MINIMIZED window at Windows login.
# Remove it again with remove_autostart.ps1. Nothing hidden: the window is visible in the taskbar.
$ErrorActionPreference = "Stop"
$dir = $PSScriptRoot
$startup = [Environment]::GetFolderPath("Startup")
$lnkPath = Join-Path $startup "Public Assistant Bot.lnk"

$shell = New-Object -ComObject WScript.Shell
$lnk = $shell.CreateShortcut($lnkPath)
$lnk.TargetPath = Join-Path $env:SystemRoot "System32\cmd.exe"
$lnk.Arguments = "/c `"$(Join-Path $dir 'run.bat')`""
$lnk.WorkingDirectory = $dir
$lnk.WindowStyle = 7   # minimized
$lnk.Description = "Public multi-user Telegram assistant (PublicAssistant)"
$lnk.Save()
Write-Host "Autostart installed: $lnkPath"
