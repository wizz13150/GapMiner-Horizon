param(
    [string[]]$HistoryFiles = @(
        'C:\Users\wizz\AppData\Local\Gapcoin\GapMiner Horizon\history\exact-gaps-v1.jsonl',
        'C:\Users\wizz\AppData\Local\Gapcoin\GapMiner Horizon Community\history\exact-gaps-v1.jsonl'
    ),
    [string]$StageRoot = 'C:\Gapcoin\stage',
    [int]$TelemetryTailLines = 256
)

$ErrorActionPreference = 'Stop'

$seen = @{}
$byRun = @{}
$runIds = @{}
foreach ($historyFile in $HistoryFiles) {
    Get-Content -LiteralPath $historyFile | ForEach-Object {
        if ([string]::IsNullOrWhiteSpace($_)) { return }
        $record = $_ | ConvertFrom-Json
        $historyId = [string]$record.history_id
        if ($seen.ContainsKey($historyId)) { return }
        $seen[$historyId] = $true

        $runId = [string]$record.run_id
        $runIds[$runId] = $true
        $merit = [double]::Parse(
            [string]$record.merit_decimal,
            [Globalization.CultureInfo]::InvariantCulture)
        if (-not $byRun.ContainsKey($runId)) {
            $byRun[$runId] = [pscustomobject]@{
                count = 0
                ge26 = 0
                ge27 = 0
                ge30 = 0
                max = 0.0
            }
        }
        $summary = $byRun[$runId]
        $summary.count++
        if ($merit -ge 26.0) { $summary.ge26++ }
        if ($merit -ge 27.0) { $summary.ge27++ }
        if ($merit -ge 30.0) { $summary.ge30++ }
        if ($merit -gt $summary.max) { $summary.max = $merit }
    }
}

$runMap = @{}
Get-ChildItem -LiteralPath $StageRoot -Directory -ErrorAction SilentlyContinue |
    ForEach-Object {
        $stage = $_
        $runsPath = Join-Path $stage.FullName 'runs'
        if (-not (Test-Path -LiteralPath $runsPath)) { return }
        Get-ChildItem -LiteralPath $runsPath -Directory -ErrorAction SilentlyContinue |
            ForEach-Object {
                $runDirectory = $_
                $runId = $runDirectory.Name
                if (-not $runIds.ContainsKey($runId)) { return }
                $journalPath = Join-Path $runDirectory.FullName 'gapminer-results.jsonl'
                if (-not (Test-Path -LiteralPath $journalPath)) { return }

                $lastTelemetry = $null
                Get-Content -LiteralPath $journalPath -Tail $TelemetryTailLines |
                    Where-Object { $_ -like '*"event":"mining_telemetry"*' } |
                    ForEach-Object {
                        try { $lastTelemetry = $_ | ConvertFrom-Json } catch { }
                    }
                if ($null -eq $lastTelemetry) { return }

                $candidate = [pscustomobject]@{
                    stage = $stage.Name
                    path = $runDirectory.FullName
                    intervals = [uint64]$lastTelemetry.intervals_total
                    physical_prps = [uint64]$lastTelemetry.physical_prp_total
                    elapsed = [double]$lastTelemetry.elapsed_seconds
                    accepted = [int]$lastTelemetry.accepted
                    rejected = [int]$lastTelemetry.rejected
                    stale = [int]$lastTelemetry.stale
                    errors = [int]$lastTelemetry.errors
                }
                if (-not $runMap.ContainsKey($runId) -or
                    $candidate.intervals -gt $runMap[$runId].intervals) {
                    $runMap[$runId] = $candidate
                }
            }
    }

$aggregate = @{}
foreach ($runId in $byRun.Keys) {
    $history = $byRun[$runId]
    $mapped = $runMap.ContainsKey($runId)
    $runtime = if ($mapped) { $runMap[$runId] } else { $null }
    $stageName = if ($mapped) { $runtime.stage } else { 'UNMAPPED' }
    if (-not $aggregate.ContainsKey($stageName)) {
        $aggregate[$stageName] = [pscustomobject]@{
            stage = $stageName
            runs = 0
            exact = 0
            ge26 = 0
            ge27 = 0
            ge30 = 0
            max = 0.0
            intervals = [uint64]0
            physical_prps = [uint64]0
            elapsed = 0.0
            accepted = 0
            rejected = 0
            stale = 0
            errors = 0
        }
    }
    $stage = $aggregate[$stageName]
    $stage.runs++
    $stage.exact += $history.count
    $stage.ge26 += $history.ge26
    $stage.ge27 += $history.ge27
    $stage.ge30 += $history.ge30
    if ($history.max -gt $stage.max) { $stage.max = $history.max }
    if ($mapped) {
        $stage.intervals = [uint64]($stage.intervals + $runtime.intervals)
        $stage.physical_prps = [uint64]($stage.physical_prps + $runtime.physical_prps)
        $stage.elapsed += $runtime.elapsed
        $stage.accepted += $runtime.accepted
        $stage.rejected += $runtime.rejected
        $stage.stale += $runtime.stale
        $stage.errors += $runtime.errors
    }
}

$stages = @($aggregate.Values | ForEach-Object {
    [pscustomobject]@{
        stage = $_.stage
        runs = $_.runs
        exact = $_.exact
        ge26 = $_.ge26
        ge27 = $_.ge27
        ge30 = $_.ge30
        max = [Math]::Round($_.max, 6)
        intervals = $_.intervals
        elapsed_seconds = [Math]::Round($_.elapsed, 1)
        exact_per_billion_intervals = if ($_.intervals) {
            [Math]::Round(1e9 * $_.exact / [double]$_.intervals, 6)
        } else { $null }
        m30_per_billion_intervals = if ($_.intervals) {
            [Math]::Round(1e9 * $_.ge30 / [double]$_.intervals, 6)
        } else { $null }
        accepted = $_.accepted
        rejected = $_.rejected
        stale = $_.stale
        errors = $_.errors
    }
} | Sort-Object exact -Descending)

[pscustomobject]@{
    schema = 'gapminer-m26-merit-corpus-stage-map-v1'
    unique_history_records = $seen.Count
    history_runs = $byRun.Count
    mapped_runs = $runMap.Count
    stages = $stages
} | ConvertTo-Json -Depth 5 -Compress
