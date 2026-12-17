<#
.SYNOPSIS
    Installs a Windows Scheduled Task ('SyncZwiftWorkouts') that runs
    sync-zwift-workouts.ps1 automatically on:
      1. System Wake from Sleep (Power-Troubleshooter Event ID 1, 15s delay)
      2. User Logon (15s delay)
      3. Every 15 minutes while the PC is awake

.EXAMPLE
    # HTTP mode (recommended — connects directly to cycling-mcp on Debian):
    .\install-zwift-sync-task.ps1 -ServerUrl "http://192.168.1.250:8050"

.EXAMPLE
    # SMB / NAS folder mode:
    .\install-zwift-sync-task.ps1 -SourceDir "\\debian-server\zwift_workouts"
#>
[CmdletBinding()]
param(
    [string]$ServerUrl = "",
    [string]$Token = "",
    [string]$SourceDir = "",
    [string]$ZwiftWorkoutsRoot = "",
    [int]$IntervalMinutes = 15,
    [string]$TaskName = "SyncZwiftWorkouts"
)

$ErrorActionPreference = "Stop"

if ([string]::IsNullOrWhiteSpace($ServerUrl) -and [string]::IsNullOrWhiteSpace($SourceDir)) {
    throw "Provide either -ServerUrl (e.g. http://192.168.1.250:8050) or -SourceDir (e.g. \\server\zwift_workouts)."
}

$scriptPath = (Resolve-Path (Join-Path $PSScriptRoot "sync-zwift-workouts.ps1")).Path

$launcherDir = Join-Path $env:LOCALAPPDATA "ZwiftWorkoutSync"
if (-not (Test-Path -LiteralPath $launcherDir)) {
    New-Item -ItemType Directory -Path $launcherDir -Force | Out-Null
}

# Store optional sync token encrypted via Windows DPAPI instead of plaintext in VBS / CLI args
$tokenFile = Join-Path $launcherDir "token.dpapi"
if (-not [string]::IsNullOrWhiteSpace($Token)) {
    $secToken = ConvertTo-SecureString -String $Token -AsPlainText -Force
    $encToken = ConvertFrom-SecureString -SecureString $secToken
    Set-Content -LiteralPath $tokenFile -Value $encToken -Encoding ASCII
}

$argList = @(
    "-NoProfile",
    "-WindowStyle", "Hidden",
    "-ExecutionPolicy", "Bypass",
    "-File", "`"$scriptPath`""
)
if (-not [string]::IsNullOrWhiteSpace($ServerUrl)) {
    $argList += @("-ServerUrl", "`"$ServerUrl`"")
}
if (-not [string]::IsNullOrWhiteSpace($SourceDir)) {
    $argList += @("-SourceDir", "`"$SourceDir`"")
}
if (-not [string]::IsNullOrWhiteSpace($ZwiftWorkoutsRoot)) {
    $argList += @("-ZwiftWorkoutsRoot", "`"$ZwiftWorkoutsRoot`"")
}
$arguments = $argList -join " "

# Create a tiny VBScript launcher so Task Scheduler runs via wscript.exe (GUI subsystem),
# preventing the brief CMD/PowerShell window flash that can interrupt fullscreen games.
$vbsPath = Join-Path $launcherDir "run-hidden.vbs"
$vbsCmd = ("powershell.exe " + $arguments).Replace('"', '""')
$vbsContent = "CreateObject(""WScript.Shell"").Run ""$vbsCmd"", 0, False"
Set-Content -LiteralPath $vbsPath -Value $vbsContent -Encoding ASCII

# Build Task Scheduler XML so we can include the Wake-from-Sleep EventTrigger cleanly
# (New-ScheduledTaskTrigger does not natively expose EventTrigger in PowerShell 5.1)
$escapedVbsArgs = [System.Security.SecurityElement]::Escape("//B //Nologo `"$vbsPath`"")
$currentUser = "$env:USERDOMAIN\$env:USERNAME"
$escapedUser = [System.Security.SecurityElement]::Escape($currentUser)
$startBoundary = (Get-Date).AddMinutes(1).ToString("yyyy-MM-ddTHH:mm:ss")

$timeTriggerXml = ""
if ($IntervalMinutes -gt 0) {
    $timeTriggerXml = @"
    <TimeTrigger>
      <Repetition>
        <Interval>PT${IntervalMinutes}M</Interval>
        <StopAtDurationEnd>false</StopAtDurationEnd>
      </Repetition>
      <StartBoundary>$startBoundary</StartBoundary>
      <Enabled>true</Enabled>
    </TimeTrigger>
"@
}

$taskXml = @"
<?xml version="1.0" encoding="UTF-16"?>
<Task version="1.3" xmlns="http://schemas.microsoft.com/windows/2004/02/mit/task">
  <RegistrationInfo>
    <Description>Syncs AI-generated Zwift .zwo workouts into Documents\Zwift\Workouts on wake, logon, and schedule.</Description>
  </RegistrationInfo>
  <Triggers>
    <EventTrigger>
      <Enabled>true</Enabled>
      <Delay>PT15S</Delay>
      <Subscription>&lt;QueryList&gt;&lt;Query Id="0" Path="System"&gt;&lt;Select Path="System"&gt;*[System[Provider[@Name='Microsoft-Windows-Power-Troubleshooter'] and EventID=1]]&lt;/Select&gt;&lt;/Query&gt;&lt;/QueryList&gt;</Subscription>
    </EventTrigger>
    <LogonTrigger>
      <Enabled>true</Enabled>
      <Delay>PT15S</Delay>
      <UserId>$escapedUser</UserId>
    </LogonTrigger>
$timeTriggerXml
  </Triggers>
  <Principals>
    <Principal id="Author">
      <UserId>$escapedUser</UserId>
      <LogonType>InteractiveToken</LogonType>
      <RunLevel>LeastPrivilege</RunLevel>
    </Principal>
  </Principals>
  <Settings>
    <MultipleInstancesPolicy>IgnoreNew</MultipleInstancesPolicy>
    <DisallowStartIfOnBatteries>false</DisallowStartIfOnBatteries>
    <StopIfGoingOnBatteries>false</StopIfGoingOnBatteries>
    <AllowHardTerminate>true</AllowHardTerminate>
    <StartWhenAvailable>true</StartWhenAvailable>
    <RunOnlyIfNetworkAvailable>true</RunOnlyIfNetworkAvailable>
    <IdleSettings>
      <StopOnIdleEnd>false</StopOnIdleEnd>
      <RestartOnIdle>false</RestartOnIdle>
    </IdleSettings>
    <AllowStartOnDemand>true</AllowStartOnDemand>
    <Enabled>true</Enabled>
    <Hidden>false</Hidden>
    <ExecutionTimeLimit>PT5M</ExecutionTimeLimit>
    <Priority>7</Priority>
  </Settings>
  <Actions Context="Author">
    <Exec>
      <Command>wscript.exe</Command>
      <Arguments>$escapedVbsArgs</Arguments>
    </Exec>
  </Actions>
</Task>
"@

Register-ScheduledTask -TaskName $TaskName -Xml $taskXml -Force | Out-Null
Write-Host "Installed Scheduled Task '$TaskName' for user $currentUser." -ForegroundColor Green
$scheduleNote = if ($IntervalMinutes -gt 0) { ", and every $IntervalMinutes minutes" } else { " (periodic timer disabled)" }
Write-Host "Triggers: Wake from sleep (+15s), User logon (+15s)$scheduleNote."
Write-Host "Hidden launcher: $vbsPath (zero console flash)"
Write-Host "Log file: $env:LOCALAPPDATA\ZwiftWorkoutSync\sync.log"
Write-Host ""
Write-Host "Running an initial sync test now..."
Start-ScheduledTask -TaskName $TaskName
