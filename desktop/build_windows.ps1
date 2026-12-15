<#
.SYNOPSIS
    Builds the standalone Windows desktop app (CyclingCoach.exe), a portable ZIP,
    and (if Inno Setup 6 is installed) a single double-clickable CyclingCoach-Setup.exe.

.DESCRIPTION
    Uses an isolated Python virtual environment under desktop\.venv so your existing
    Docker setup and global Python environment are never modified or polluted.
    Your friends do NOT need Python installed to run the resulting installer or app.
#>
[CmdletBinding()]
param(
    [switch]$SkipVenvInstall,
    [switch]$SkipInstaller
)

$ErrorActionPreference = "Stop"

$DesktopDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoRoot   = Split-Path -Parent $DesktopDir
$VenvDir    = Join-Path $DesktopDir ".venv"
$VenvPython = Join-Path $VenvDir "Scripts\python.exe"
$DistDir    = Join-Path $DesktopDir "dist"
$BuildDir   = Join-Path $DesktopDir "build"
$OutputDir  = Join-Path $DesktopDir "output"

Write-Host "=== AI Cycling Coach - Windows Desktop Builder ===" -ForegroundColor Cyan
Write-Host "Repository root : $RepoRoot"
Write-Host "Isolated venv   : $VenvDir"

if (-not (Test-Path $VenvPython)) {
    Write-Host "`n[1/4] Creating isolated build virtualenv..." -ForegroundColor Yellow
    python -m venv $VenvDir
    if ($LASTEXITCODE -ne 0) { throw "Failed to create virtual environment." }
}

if (-not $SkipVenvInstall) {
    Write-Host "`n[2/4] Installing desktop dependencies into desktop\.venv..." -ForegroundColor Yellow
    & $VenvPython -m pip install --upgrade pip
    if ($LASTEXITCODE -ne 0) { throw "pip upgrade failed." }
    & $VenvPython -m pip install -r (Join-Path $DesktopDir "requirements.txt")
    if ($LASTEXITCODE -ne 0) { throw "Dependency install failed." }
} else {
    Write-Host "`n[2/4] Skipping dependency install (-SkipVenvInstall)." -ForegroundColor DarkGray
}

Write-Host "`n[3/4] Packaging standalone Windows app with PyInstaller..." -ForegroundColor Yellow
if (Test-Path $DistDir)  { Remove-Item -Recurse -Force $DistDir }
if (Test-Path $BuildDir) { Remove-Item -Recurse -Force $BuildDir }
New-Item -ItemType Directory -Force -Path $OutputDir | Out-Null

& $VenvPython -m PyInstaller `
    --noconfirm `
    --clean `
    --distpath $DistDir `
    --workpath $BuildDir `
    (Join-Path $DesktopDir "cycling_coach.spec")
if ($LASTEXITCODE -ne 0) { throw "PyInstaller build failed." }

$AppBundle = Join-Path $DistDir "CyclingCoach"
$PortableZip = Join-Path $OutputDir "CyclingCoach-Windows-Portable.zip"
if (Test-Path $PortableZip) { Remove-Item -Force $PortableZip }
Write-Host "Creating portable ZIP: $PortableZip"
Compress-Archive -Path (Join-Path $AppBundle "*") -DestinationPath $PortableZip -CompressionLevel Optimal

Write-Host "`n[4/4] Checking for Inno Setup 6 (ISCC.exe) to build CyclingCoach-Setup.exe..." -ForegroundColor Yellow
$IsccCandidates = @(
    "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe",
    "${env:ProgramFiles}\Inno Setup 6\ISCC.exe",
    "${env:LOCALAPPDATA}\Programs\Inno Setup 6\ISCC.exe"
)
$Iscc = $IsccCandidates | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $Iscc) {
    $cmd = Get-Command iscc -ErrorAction SilentlyContinue
    if ($cmd) { $Iscc = $cmd.Source }
}

if (-not $SkipInstaller -and $Iscc) {
    Write-Host "Found Inno Setup compiler: $Iscc" -ForegroundColor Green
    & $Iscc (Join-Path $DesktopDir "installer.iss")
    if ($LASTEXITCODE -ne 0) { throw "Inno Setup compilation failed." }
    Write-Host "`nSUCCESS! Ready to share:" -ForegroundColor Green
    Write-Host "  Installer : $(Join-Path $OutputDir 'CyclingCoach-Setup.exe')" -ForegroundColor Green
    Write-Host "  Portable  : $PortableZip" -ForegroundColor Green
} else {
    Write-Host "`nPyInstaller build and Portable ZIP succeeded!" -ForegroundColor Green
    Write-Host "  App folder : $AppBundle\CyclingCoach.exe" -ForegroundColor Green
    Write-Host "  Portable   : $PortableZip" -ForegroundColor Green
    if (-not $SkipInstaller) {
        Write-Host "`nTo also produce a single CyclingCoach-Setup.exe installer, install Inno Setup 6 once:" -ForegroundColor Yellow
        Write-Host "  winget install JRSoftware.InnoSetup" -ForegroundColor White
        Write-Host "Then re-run: .\desktop\build_windows.ps1 -SkipVenvInstall" -ForegroundColor White
    }
}
