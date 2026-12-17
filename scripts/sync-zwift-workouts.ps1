<#
.SYNOPSIS
    Syncs staged Zwift (.zwo) workout files from the Cycling Coach server (or a
    shared/NAS folder) into the local Windows Zwift custom workouts folders.

.DESCRIPTION
    Supports two source modes:
      1. HTTP mode (recommended — zero Samba/NAS setup, works over LAN & Tailscale):
         .\sync-zwift-workouts.ps1 -ServerUrl "http://192.168.1.250:8050"
      2. SMB/NAS/Folder mode:
         .\sync-zwift-workouts.ps1 -SourceDir "\\debian-server\zwift_workouts"

    Maps each rider folder to their Zwift user ID under Documents\Zwift\Workouts\:
      - andy  -> 140254
      - chris -> 6189916

    Compares SHA-256 hashes so only new or modified .zwo files are downloaded/copied.
    Skips syncing and removes local cycling-coach custom workouts older than MaxAgeDays
    (default 7 days), while leaving manually created / non-coach workouts untouched.
    Retries automatically for a short window in case the PC just woke from sleep and
    networking is still reconnecting.
#>
[CmdletBinding()]
param(
    # Base URL of the cycling-mcp server (e.g. http://<debian-host-ip>:8050)
    [string]$ServerUrl = "",

    # Optional bearer token if WORKOUT_SYNC_TOKEN is set on the server
    [string]$Token = "",

    # Alternative: UNC/NAS/local staging directory containing <rider>\*.zwo subfolders
    [string]$SourceDir = "",

    # Local Zwift Workouts root (auto-detects AppData\Local\Zwift\Workouts on modern Zwift,
    # falling back to Documents\Zwift\Workouts)
    [string]$ZwiftWorkoutsRoot = "",

    # Rider folder -> Zwift numeric user ID mapping
    [hashtable]$RiderMap = @{
        "andy"  = "140254"
        "chris" = "6189916"
    },

    # Retry settings to handle network reconnect delay right after waking from sleep
    [int]$MaxRetries = 4,
    [int]$RetryDelaySeconds = 10,

    # Remove cycling-coach custom workouts older than this many days (0 = disable cleanup)
    [int]$MaxAgeDays = 7
)

$ErrorActionPreference = "Stop"

$logDir = Join-Path $env:LOCALAPPDATA "ZwiftWorkoutSync"
if (-not (Test-Path $logDir)) {
    New-Item -ItemType Directory -Path $logDir -Force | Out-Null
}
$logFile = Join-Path $logDir "sync.log"

function Write-Log {
    param([string]$Message, [string]$Level = "INFO")
    $stamp = (Get-Date).ToString("yyyy-MM-dd HH:mm:ss")
    $line = "[$stamp] [$Level] $Message"
    Add-Content -Path $logFile -Value $line -Encoding UTF8
    Write-Output $line
}

function Get-FileSha256 {
    param([string]$Path)
    if (-not (Test-Path -LiteralPath $Path)) { return "" }
    return (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash.ToLowerInvariant()
}

function Test-IsSafeWorkoutFilename {
    param([string]$Name)
    if ([string]::IsNullOrWhiteSpace($Name)) { return $false }
    if ($Name.Contains("..") -or $Name.Contains("\") -or $Name.Contains("/") -or $Name.Contains(":")) {
        return $false
    }
    if ([System.IO.Path]::GetFileName($Name) -ne $Name) {
        return $false
    }
    return ($Name -match '^[A-Za-z0-9][A-Za-z0-9._ -]{0,120}\.zwo$')
}

function Read-SafeXmlDocument {
    param([string]$Path)
    $settings = New-Object System.Xml.XmlReaderSettings
    $settings.DtdProcessing = [System.Xml.DtdProcessing]::Prohibit
    $settings.XmlResolver = $null
    $reader = $null
    try {
        $reader = [System.Xml.XmlReader]::Create($Path, $settings)
        $doc = New-Object System.Xml.XmlDocument
        $doc.XmlResolver = $null
        $doc.Load($reader)
        return $doc
    } finally {
        if ($null -ne $reader) { $reader.Dispose() }
    }
}

function Test-IsValidWorkoutXml {
    param([string]$Path)
    try {
        $doc = Read-SafeXmlDocument -Path $Path
        return ($null -ne $doc.DocumentElement -and $doc.DocumentElement.Name -eq "workout_file")
    } catch {
        return $false
    }
}

function Get-StoredSyncToken {
    param([string]$TokenFile)
    if (-not (Test-Path -LiteralPath $TokenFile)) { return "" }
    $bstr = [IntPtr]::Zero
    try {
        $enc = (Get-Content -LiteralPath $TokenFile -Raw -Encoding ASCII).Trim()
        if ([string]::IsNullOrWhiteSpace($enc)) { return "" }
        $sec = ConvertTo-SecureString -String $enc
        $bstr = [System.Runtime.InteropServices.Marshal]::SecureStringToBSTR($sec)
        return [System.Runtime.InteropServices.Marshal]::PtrToStringBSTR($bstr)
    } catch {
        Write-Log "Could not decrypt stored sync token from '$TokenFile': $($_.Exception.Message)" "WARN"
        return ""
    } finally {
        if ($bstr -ne [IntPtr]::Zero) {
            [System.Runtime.InteropServices.Marshal]::ZeroFreeBSTR($bstr)
        }
    }
}

function Test-IsCyclingCoachWorkout {
    param([string]$Path)
    if (-not (Test-Path -LiteralPath $Path)) { return $false }

    $coachPattern = '(?i)\b(ai\s+(cycling\s+)?coach|cycling[\s_-]+coach)\b'
    try {
        $doc = Read-SafeXmlDocument -Path $Path
        $wf = $doc.workout_file
        if ($null -eq $wf) { return $false }

        $author = if ($wf.author -is [string]) { $wf.author } elseif ($null -ne $wf.author) { [string]$wf.author.InnerText } else { "" }
        if ($author -match $coachPattern) { return $true }

        $category = if ($wf.category -is [string]) { $wf.category } elseif ($null -ne $wf.category) { [string]$wf.category.InnerText } else { "" }
        if ($category -match $coachPattern) { return $true }

        if ($null -ne $wf.tags -and $null -ne $wf.tags.tag) {
            foreach ($tag in @($wf.tags.tag)) {
                $tagName = [string]$tag.name
                if ($tagName -match $coachPattern) { return $true }
            }
        }
    } catch {
        return $false
    }
    return $false
}

function Parse-UtcTimestamp {
    param([string]$Value)
    if ([string]::IsNullOrWhiteSpace($Value)) { return $null }
    $dto = [DateTimeOffset]::MinValue
    $ok = [DateTimeOffset]::TryParse(
        $Value,
        [System.Globalization.CultureInfo]::InvariantCulture,
        [System.Globalization.DateTimeStyles]::RoundtripKind,
        [ref]$dto
    )
    if ($ok) { return $dto.UtcDateTime }
    return $null
}

if ([string]::IsNullOrWhiteSpace($ZwiftWorkoutsRoot)) {
    $localAppZwift = Join-Path $env:LOCALAPPDATA "Zwift\Workouts"
    if (Test-Path -LiteralPath $localAppZwift) {
        $ZwiftWorkoutsRoot = $localAppZwift
    } else {
        $ZwiftWorkoutsRoot = Join-Path ([Environment]::GetFolderPath("MyDocuments")) "Zwift\Workouts"
    }
}

if ([string]::IsNullOrWhiteSpace($ServerUrl) -and [string]::IsNullOrWhiteSpace($SourceDir)) {
    Write-Log "Provide either -ServerUrl (e.g. http://192.168.1.250:8050) or -SourceDir (e.g. \\server\zwift_workouts)." "ERROR"
    exit 1
}

$totalCopied = 0
$totalSkipped = 0
$totalRemoved = 0
$totalErrors = 0
$cutoffUtc = if ($MaxAgeDays -gt 0) { (Get-Date).ToUniversalTime().AddDays(-$MaxAgeDays) } else { $null }

if (-not [string]::IsNullOrWhiteSpace($ServerUrl)) {
    $baseUrl = $ServerUrl.TrimEnd("/")
    $effectiveToken = $Token
    if ([string]::IsNullOrWhiteSpace($effectiveToken)) {
        $tokenFile = Join-Path $logDir "token.dpapi"
        $effectiveToken = Get-StoredSyncToken -TokenFile $tokenFile
    }
    $headers = @{}
    if (-not [string]::IsNullOrWhiteSpace($effectiveToken)) {
        $headers["Authorization"] = "Bearer $effectiveToken"
    }

    foreach ($rider in $RiderMap.Keys) {
        $zwiftId = $RiderMap[$rider]
        $destDir = Join-Path $ZwiftWorkoutsRoot $zwiftId
        if (-not (Test-Path -LiteralPath $destDir)) {
            New-Item -ItemType Directory -Path $destDir -Force | Out-Null
        }
        $destDirPrefix = ([System.IO.Path]::GetFullPath($destDir)).TrimEnd('\', '/') + [System.IO.Path]::DirectorySeparatorChar

        $manifestUrl = "$baseUrl/workouts/$rider"
        $manifest = $null
        for ($attempt = 1; $attempt -le $MaxRetries; $attempt++) {
            try {
                $manifest = Invoke-RestMethod -Uri $manifestUrl -Headers $headers -TimeoutSec 15 -Method Get
                break
            } catch {
                if ($attempt -lt $MaxRetries) {
                    Write-Log "Waiting for $manifestUrl (attempt $attempt/$MaxRetries): $($_.Exception.Message)" "WARN"
                    Start-Sleep -Seconds $RetryDelaySeconds
                } else {
                    Write-Log "Failed to fetch manifest for '$rider' from $manifestUrl : $($_.Exception.Message)" "ERROR"
                    $totalErrors++
                }
            }
        }

        if ($null -eq $manifest -or $null -eq $manifest.workouts) {
            continue
        }

        foreach ($item in $manifest.workouts) {
            $fileName = [string]$item.filename
            if (-not (Test-IsSafeWorkoutFilename -Name $fileName)) {
                Write-Log "Rejected unsafe workout filename '$fileName' from server manifest for '$rider'." "ERROR"
                $totalErrors++
                continue
            }

            $remoteHash = ([string]$item.sha256).ToLowerInvariant()
            $remoteModifiedUtc = Parse-UtcTimestamp -Value ([string]$item.modified_at)

            if ($null -ne $cutoffUtc -and $null -ne $remoteModifiedUtc -and $remoteModifiedUtc -lt $cutoffUtc) {
                $totalSkipped++
                continue
            }

            $destPath = Join-Path $destDir $fileName
            $resolvedDest = [System.IO.Path]::GetFullPath($destPath)
            if (-not $resolvedDest.StartsWith($destDirPrefix, [System.StringComparison]::OrdinalIgnoreCase)) {
                Write-Log "Rejected destination path outside workouts directory for '$fileName'." "ERROR"
                $totalErrors++
                continue
            }

            $localHash = Get-FileSha256 -Path $destPath

            if ($localHash -eq $remoteHash -and -not [string]::IsNullOrWhiteSpace($remoteHash)) {
                $totalSkipped++
                continue
            }

            $fileUrl = "$baseUrl/workouts/$rider/$([Uri]::EscapeDataString($fileName))"
            try {
                $tmpPath = "$destPath.tmp"
                Invoke-WebRequest -Uri $fileUrl -Headers $headers -OutFile $tmpPath -TimeoutSec 20 -UseBasicParsing
                if (-not (Test-IsValidWorkoutXml -Path $tmpPath)) {
                    Remove-Item -LiteralPath $tmpPath -Force -ErrorAction SilentlyContinue
                    Write-Log "Rejected invalid XML payload downloaded from '$fileUrl'." "ERROR"
                    $totalErrors++
                    continue
                }
                Move-Item -LiteralPath $tmpPath -Destination $destPath -Force
                if ($null -ne $remoteModifiedUtc) {
                    (Get-Item -LiteralPath $destPath).LastWriteTimeUtc = $remoteModifiedUtc
                }
                Write-Log "Synced '$rider/$fileName' -> '$destPath'"
                $totalCopied++
            } catch {
                if (Test-Path -LiteralPath "$destPath.tmp") {
                    Remove-Item -LiteralPath "$destPath.tmp" -Force -ErrorAction SilentlyContinue
                }
                Write-Log "Failed downloading '$fileUrl': $($_.Exception.Message)" "ERROR"
                $totalErrors++
            }
        }
    }
} else {
    # SMB / NAS / local folder mode
    $sourceReady = $false
    for ($attempt = 1; $attempt -le $MaxRetries; $attempt++) {
        if (Test-Path -LiteralPath $SourceDir) {
            $sourceReady = $true
            break
        }
        if ($attempt -lt $MaxRetries) {
            Write-Log "Waiting for source folder '$SourceDir' (attempt $attempt/$MaxRetries)..." "WARN"
            Start-Sleep -Seconds $RetryDelaySeconds
        }
    }

    if (-not $sourceReady) {
        Write-Log "Source directory '$SourceDir' is not reachable." "ERROR"
        exit 1
    }

    foreach ($rider in $RiderMap.Keys) {
        $zwiftId = $RiderMap[$rider]
        $riderSource = Join-Path $SourceDir $rider
        if (-not (Test-Path -LiteralPath $riderSource)) {
            continue
        }

        $destDir = Join-Path $ZwiftWorkoutsRoot $zwiftId
        if (-not (Test-Path -LiteralPath $destDir)) {
            New-Item -ItemType Directory -Path $destDir -Force | Out-Null
        }

        $files = Get-ChildItem -LiteralPath $riderSource -Filter "*.zwo" -File -ErrorAction SilentlyContinue
        foreach ($file in $files) {
            if ($null -ne $cutoffUtc -and $file.LastWriteTimeUtc -lt $cutoffUtc) {
                $totalSkipped++
                continue
            }

            $destPath = Join-Path $destDir $file.Name
            $srcHash = Get-FileSha256 -Path $file.FullName
            $dstHash = Get-FileSha256 -Path $destPath

            if ($srcHash -eq $dstHash) {
                $totalSkipped++
                continue
            }

            try {
                Copy-Item -LiteralPath $file.FullName -Destination $destPath -Force
                Write-Log "Copied '$rider/$($file.Name)' -> '$destPath'"
                $totalCopied++
            } catch {
                Write-Log "Failed copying '$($file.FullName)': $($_.Exception.Message)" "ERROR"
                $totalErrors++
            }
        }
    }
}

if ($null -ne $cutoffUtc) {
    foreach ($rider in $RiderMap.Keys) {
        $zwiftId = $RiderMap[$rider]
        $destDir = Join-Path $ZwiftWorkoutsRoot $zwiftId
        if (-not (Test-Path -LiteralPath $destDir)) {
            continue
        }

        $localFiles = Get-ChildItem -LiteralPath $destDir -Filter "*.zwo" -File -ErrorAction SilentlyContinue
        foreach ($localFile in $localFiles) {
            if ($localFile.LastWriteTimeUtc -ge $cutoffUtc) {
                continue
            }
            if (-not (Test-IsCyclingCoachWorkout -Path $localFile.FullName)) {
                continue
            }

            try {
                Remove-Item -LiteralPath $localFile.FullName -Force
                Write-Log "Removed expired workout '$rider/$($localFile.Name)' (last modified $($localFile.LastWriteTime.ToString('yyyy-MM-dd')))"
                $totalRemoved++
            } catch {
                Write-Log "Failed removing expired workout '$($localFile.FullName)': $($_.Exception.Message)" "ERROR"
                $totalErrors++
            }
        }
    }
}

Write-Log "Sync complete: $totalCopied updated, $totalSkipped unchanged, $totalRemoved removed, $totalErrors errors."

# Keep log file under 500 lines
try {
    $lines = Get-Content -LiteralPath $logFile -ErrorAction SilentlyContinue
    if ($lines -and $lines.Count -gt 500) {
        $lines | Select-Object -Last 500 | Set-Content -LiteralPath $logFile -Encoding UTF8
    }
} catch {}

if ($totalErrors -gt 0) {
    exit 1
}
