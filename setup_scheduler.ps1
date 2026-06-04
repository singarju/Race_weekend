# setup_scheduler.ps1
# Registers a Windows Task Scheduler job to run main.py every day at 8:00 AM.

$TaskName  = "F1Predictor"
$ScriptDir = "C:\Users\singh\f1_predictor"
$PythonExe = (Get-Command python -ErrorAction SilentlyContinue).Source

if (-not $PythonExe) {
    Write-Error "Python not found in PATH. Install Python and try again."
    exit 1
}

$MainScript = Join-Path $ScriptDir "main.py"

if (Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue) {
    Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false
    Write-Host "Removed existing task."
}

$Action = New-ScheduledTaskAction `
    -Execute $PythonExe `
    -Argument $MainScript `
    -WorkingDirectory $ScriptDir

$Trigger = New-ScheduledTaskTrigger -Daily -At "08:00"

$Settings = New-ScheduledTaskSettingsSet `
    -ExecutionTimeLimit (New-TimeSpan -Minutes 10) `
    -StartWhenAvailable `
    -WakeToRun:$false

$Principal = New-ScheduledTaskPrincipal `
    -UserId $env:USERNAME `
    -LogonType Interactive `
    -RunLevel Limited

$Desc = "Daily F1 race prediction - sends email on Grand Prix mornings"

Register-ScheduledTask `
    -TaskName $TaskName `
    -Action $Action `
    -Trigger $Trigger `
    -Settings $Settings `
    -Principal $Principal `
    -Description $Desc | Out-Null

Write-Host "Task '$TaskName' registered successfully." -ForegroundColor Green
Write-Host "  Runs daily at 08:00 AM using: $PythonExe"
Write-Host "  Script: $MainScript"
Write-Host ""
Write-Host "To run immediately: Start-ScheduledTask -TaskName '$TaskName'"
Write-Host "To view in GUI: taskschd.msc"
