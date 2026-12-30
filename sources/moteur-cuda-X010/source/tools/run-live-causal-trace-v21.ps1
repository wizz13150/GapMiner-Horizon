$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest

$stage = 'C:\Gapcoin\stage\Horizon-ANCHOR2-E2E-20260824-v1'
$task = 'GapMiner-Horizon-ANCHOR2-E2E-20260824-v1'
$activeLauncher = Join-Path $stage 'launch-visible-endpoint-first-exact-m22-b4096-l4.ps1'
$winnerLauncher = Join-Path $stage 'launch-visible-smallpower-w5-v21.ps1.incoming'
$traceLauncher = Join-Path $stage 'launch-visible-smallpower-w5-v21-trace3090.ps1.incoming'
$ui = Join-Path $stage 'GapMiner-Horizon-SMALLPOWER-W5-K16-TPI4-8M-Q64-v21.exe'
$engine = Join-Path $stage 'miner\gapminer.exe'
$trace = Join-Path $stage 'traces\crt-causal-v21-3090-live.log'
$winnerSha = '3AFC5C29236DBF3813CE2835A99E3BBB42FF380FC6469B5641158542B1BB0385'
$traceSha = '51FE635D2C94779683524E6C8ECC4BA4F238FE4C89E63F82866499780D9ED156'

function Get-Sha256([string]$Path) {
    (Get-FileHash -Algorithm SHA256 -LiteralPath $Path).Hash
}

function Get-Owned {
    @(Get-CimInstance Win32_Process | Where-Object {
        $_.ExecutablePath -and $_.ExecutablePath -like ($stage + '\*')
    })
}

function Stop-Owned {
    @(Get-Owned | Where-Object Name -eq 'gapminer.exe') | ForEach-Object {
        Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue
    }
    Start-Sleep -Milliseconds 250
    @(Get-Owned) | ForEach-Object {
        Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue
    }
    $deadline = (Get-Date).AddSeconds(10)
    while ((Get-Date) -lt $deadline -and @(Get-Owned).Count -ne 0) {
        Start-Sleep -Milliseconds 100
    }
    if (@(Get-Owned).Count -ne 0) { throw 'owned processes did not stop' }
}

function Publish-Verified([string]$Source, [string]$Destination, [string]$ExpectedSha) {
    if ((Get-Sha256 $Source) -ne $ExpectedSha) { throw "source hash mismatch: $Source" }
    $temporary = $Destination + '.txn-trace'
    Copy-Item -LiteralPath $Source -Destination $temporary -Force
    if ((Get-Sha256 $temporary) -ne $ExpectedSha) { throw 'temporary hash mismatch' }
    Move-Item -LiteralPath $temporary -Destination $Destination -Force
    if ((Get-Sha256 $Destination) -ne $ExpectedSha) { throw 'published hash mismatch' }
}

function Wait-Topology([int]$Workers, [int]$TimeoutSeconds) {
    $deadline = (Get-Date).AddSeconds($TimeoutSeconds)
    do {
        $owned = @(Get-Owned)
        $uis = @($owned | Where-Object ExecutablePath -eq $ui)
        $workerProcesses = @($owned | Where-Object ExecutablePath -eq $engine)
        if ($owned.Count -eq ($Workers + 1) -and
            $uis.Count -eq 1 -and
            $workerProcesses.Count -eq $Workers) {
            return
        }
        Start-Sleep -Milliseconds 250
    } while ((Get-Date) -lt $deadline)
    throw "topology timeout owned=$($owned.Count) ui=$($uis.Count) workers=$($workerProcesses.Count)"
}

$result = [ordered]@{
    status = 'not_started'
    trace = $trace
    run = $null
    restored = $false
    error = $null
}

try {
    if ((Get-Sha256 $activeLauncher) -ne $winnerSha -or
        (Get-Sha256 $winnerLauncher) -ne $winnerSha) {
        throw 'winner launcher identity mismatch'
    }
    if ((Get-Sha256 $traceLauncher) -ne $traceSha) {
        throw 'trace launcher identity mismatch'
    }
    Wait-Topology 2 5
    if (Test-Path -LiteralPath $trace) {
        $backup = $trace + '.previous-' + (Get-Date -Format 'yyyyMMddTHHmmss')
        Move-Item -LiteralPath $trace -Destination $backup
    }
    $beforeRuns = @((Get-ChildItem -LiteralPath (Join-Path $stage 'runs') -Directory).FullName)
    & "$env:SystemRoot\System32\msg.exe" '*' /TIME:5 `
        'RED FLAG - REAL 3090 CAUSAL CANARY START' 2>$null | Out-Null
    Stop-ScheduledTask -TaskName $task -ErrorAction SilentlyContinue
    Stop-Owned
    Publish-Verified $traceLauncher $activeLauncher $traceSha
    Start-ScheduledTask -TaskName $task
    Wait-Topology 1 35
    $deadline = (Get-Date).AddSeconds(55)
    while ((Get-Date) -lt $deadline) {
        Wait-Topology 1 2
        Start-Sleep -Milliseconds 500
    }
    $newRuns = @((Get-ChildItem -LiteralPath (Join-Path $stage 'runs') -Directory).FullName |
        Where-Object { $_ -notin $beforeRuns })
    if ($newRuns.Count -ne 0) { $result.run = $newRuns[-1] }
    $result.status = 'measured'
} catch {
    $result.status = 'failed'
    $result.error = $_.Exception.Message
} finally {
    try {
        Stop-ScheduledTask -TaskName $task -ErrorAction SilentlyContinue
        Stop-Owned
        Publish-Verified $winnerLauncher $activeLauncher $winnerSha
        Start-ScheduledTask -TaskName $task
        Wait-Topology 2 35
        $result.restored = $true
        & "$env:SystemRoot\System32\msg.exe" '*' /TIME:5 `
            'GREEN FLAG - CAUSAL CANARY END - V21 BOTH GPUs RESTORED' 2>$null | Out-Null
    } catch {
        $result.error = "RESTORE FAILURE: $($_.Exception.Message); $($result.error)"
    }
}

$result.trace_exists = Test-Path -LiteralPath $trace
$result.trace_bytes = if ($result.trace_exists) { (Get-Item -LiteralPath $trace).Length } else { 0 }
$result | ConvertTo-Json -Compress
