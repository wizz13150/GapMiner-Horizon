[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string]$RemoteHost,

    [Parameter(Mandatory = $true)]
    [string]$RemoteUser,

    [Parameter(Mandatory = $true)]
    [string]$IdentityFile,

    [Parameter(Mandatory = $true)]
    [string]$RemotePath,

    [Parameter(Mandatory = $true)]
    [string]$LocalPath,

    [string]$ExpectedGpuUuid = '',

    [int]$ReconnectDelayMilliseconds = 750
)

$ErrorActionPreference = 'Stop'
$utf8NoBom = New-Object System.Text.UTF8Encoding($false)

if (-not (Test-Path -LiteralPath $IdentityFile -PathType Leaf)) {
    throw "SSH identity file does not exist: $IdentityFile"
}

$localDirectory = Split-Path -Parent $LocalPath
if (-not (Test-Path -LiteralPath $localDirectory -PathType Container)) {
    New-Item -ItemType Directory -Path $localDirectory -Force | Out-Null
}

$logPath = "$LocalPath.relay.log"

function Write-RelayLog([string]$Message) {
    $line = ('{0:o} {1}{2}' -f [DateTime]::UtcNow, $Message, [Environment]::NewLine)
    [IO.File]::AppendAllText($logPath, $line, $utf8NoBom)
}

function Read-LocalCursor {
    $cursor = [pscustomobject]@{ RunId = ''; Sequence = [int64]0 }
    if (-not (Test-Path -LiteralPath $LocalPath -PathType Leaf)) {
        return $cursor
    }

    $lastLine = [IO.File]::ReadLines($LocalPath) |
        Where-Object { -not [string]::IsNullOrWhiteSpace($_) } |
        Select-Object -Last 1
    if ([string]::IsNullOrWhiteSpace($lastLine)) {
        return $cursor
    }

    try {
        $record = $lastLine | ConvertFrom-Json
        if ($record.schema -in @('gapcoin-frontier-telemetry-v1', 'frontier-highbit-gap-candidate-v2') -and
            -not [string]::IsNullOrWhiteSpace([string]$record.run_id) -and
            [int64]$record.sequence -gt 0) {
            $cursor.RunId = [string]$record.run_id
            $cursor.Sequence = [int64]$record.sequence
        }
    } catch {
        throw "Existing local relay target has an invalid final JSONL record: $LocalPath"
    }
    return $cursor
}

$cursor = Read-LocalCursor
Write-RelayLog "Relay starting: $RemoteUser@${RemoteHost}:$RemotePath -> $LocalPath; cursor run=$($cursor.RunId) sequence=$($cursor.Sequence)."

$escapedRemotePath = $RemotePath.Replace("'", "''")
$remoteProgram = @"
`$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = New-Object System.Text.UTF8Encoding(`$false)
while (-not (Test-Path -LiteralPath '$escapedRemotePath' -PathType Leaf)) {
    Start-Sleep -Milliseconds 100
}
# A producer file can be hundreds of MiB or more.  Replaying it from byte zero
# on every reconnect stalls the host and duplicates work already represented by
# the local cursor.  Seed from a bounded tail, then follow only newly appended
# complete lines; the run_id/sequence gate below remains the authority for
# deduplication.
Get-Content -LiteralPath '$escapedRemotePath' -Encoding UTF8 -Tail 8192 -Wait
"@
$encodedRemoteProgram = [Convert]::ToBase64String([Text.Encoding]::Unicode.GetBytes($remoteProgram))

while ($true) {
    $arguments = @(
        '-i', ('"{0}"' -f $IdentityFile),
        '-o', 'BatchMode=yes',
        '-o', 'ServerAliveInterval=5',
        '-o', 'ServerAliveCountMax=3',
        ('{0}@{1}' -f $RemoteUser, $RemoteHost),
        'powershell.exe', '-NoLogo', '-NoProfile', '-NonInteractive', '-EncodedCommand', $encodedRemoteProgram
    ) -join ' '

    $startInfo = New-Object Diagnostics.ProcessStartInfo
    $startInfo.FileName = 'ssh.exe'
    $startInfo.Arguments = $arguments
    $startInfo.UseShellExecute = $false
    $startInfo.CreateNoWindow = $true
    $startInfo.RedirectStandardOutput = $true
    $startInfo.RedirectStandardError = $true
    $process = New-Object Diagnostics.Process
    $process.StartInfo = $startInfo
    if (-not $process.Start()) {
        throw 'Could not start ssh.exe for telemetry relay.'
    }

    Write-RelayLog "SSH stream connected (PID $($process.Id))."
    try {
        while (($line = $process.StandardOutput.ReadLine()) -ne $null) {
            if ([string]::IsNullOrWhiteSpace($line)) { continue }
            try {
                $record = $line | ConvertFrom-Json
            } catch {
                Write-RelayLog 'Rejected a non-JSON line from SSH stream.'
                continue
            }

            $isTelemetry = $record.schema -eq 'gapcoin-frontier-telemetry-v1'
            $isGapEvent = $record.schema -eq 'frontier-highbit-gap-candidate-v2'
            if (-not $isTelemetry -and -not $isGapEvent) {
                if ($record.schema -eq 'frontier-highbit-best-probable-v2') { continue }
                Write-RelayLog "Rejected schema '$($record.schema)'."
                continue
            }
            $runId = [string]$record.run_id
            $sequence = [int64]$record.sequence
            $gpuUuid = [string]$record.gpu.uuid
            if ([string]::IsNullOrWhiteSpace($runId) -or $sequence -le 0) {
                Write-RelayLog 'Rejected record without a valid run_id/sequence.'
                continue
            }
            if ($isTelemetry -and -not [string]::IsNullOrWhiteSpace($ExpectedGpuUuid) -and
                $gpuUuid -ne $ExpectedGpuUuid) {
                Write-RelayLog "Rejected cross-wired GPU UUID '$gpuUuid'; expected '$ExpectedGpuUuid'."
                continue
            }
            if (-not [string]::IsNullOrWhiteSpace($cursor.RunId) -and $runId -ne $cursor.RunId) {
                Write-RelayLog "Rejected unexpected run transition '$($cursor.RunId)' -> '$runId'."
                continue
            }
            if ($runId -eq $cursor.RunId -and $sequence -le $cursor.Sequence) {
                continue
            }
            [IO.File]::AppendAllText($LocalPath, $line + [Environment]::NewLine, $utf8NoBom)
            $cursor.RunId = $runId
            $cursor.Sequence = $sequence
        }
    } finally {
        if (-not $process.HasExited) { $process.Kill() }
        $stderr = $process.StandardError.ReadToEnd().Trim()
        $process.Dispose()
        Write-RelayLog "SSH stream ended. $stderr"
    }
    Start-Sleep -Milliseconds $ReconnectDelayMilliseconds
}
