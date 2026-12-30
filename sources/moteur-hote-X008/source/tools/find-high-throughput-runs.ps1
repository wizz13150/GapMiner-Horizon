param(
    [string]$Root = 'C:\Gapcoin\stage',
    [double]$MinimumPairsPerSecond = 400000
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest

$hits = [Collections.Generic.List[object]]::new()
$files = Get-ChildItem -LiteralPath $Root -Filter 'gapminer-results.jsonl' `
    -File -Recurse -ErrorAction SilentlyContinue | Where-Object {
        $_.FullName -match 'R4-GPU-(?:[0-9a-f]{8}-)?2026082[34]T'
    }

foreach ($file in $files) {
    $best = $null
    foreach ($line in [IO.File]::ReadLines($file.FullName)) {
        if (-not $line.Contains('"event":"mining_telemetry"')) { continue }
        try { $entry = $line | ConvertFrom-Json } catch { continue }
        $pairs = [double]$entry.intervals_per_second
        if ($pairs -lt $MinimumPairsPerSecond) { continue }
        if ($null -eq $best -or $pairs -gt [double]$best.pairs_s) {
            $best = [pscustomobject]@{
                timestamp = [string]$entry.timestamp_utc
                pairs_s = $pairs
                prp_s = [double]$entry.physical_prp_per_second
                pairs_total = [double]$entry.intervals_total
                prp_total = [double]$entry.physical_prp_total
                materialized = [double]$entry.candidate_plans_materialized
                hostpow = [double]$entry.host_pow_evaluation_attempts
                submitted = [double]$entry.submitted
                accepted = [double]$entry.accepted
                errors = [double]$entry.errors
                journal = $file.FullName
            }
        }
    }
    if ($null -ne $best) { $hits.Add($best) }
}

@($hits | Sort-Object pairs_s -Descending | Select-Object -First 30) |
    ConvertTo-Json -Depth 3 -Compress
