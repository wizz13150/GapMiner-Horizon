param(
    [Parameter(Mandatory = $true)]
    [string]$Path,

    [ValidateRange(100, 100000)]
    [int]$TailLines = 20000
)

$ErrorActionPreference = 'Stop'

function Get-Median {
    param([object[]]$Values)
    $sorted = @($Values | Sort-Object)
    if ($sorted.Count -eq 0) { return 0.0 }
    $middle = [int][math]::Floor($sorted.Count / 2)
    if (($sorted.Count % 2) -ne 0) { return [double]$sorted[$middle] }
    return ([double]$sorted[$middle - 1] + [double]$sorted[$middle]) / 2.0
}

function Get-Percentile {
    param(
        [object[]]$Values,
        [double]$Fraction
    )
    $sorted = @($Values | Sort-Object)
    if ($sorted.Count -eq 0) { return 0.0 }
    $index = [int][math]::Floor(($sorted.Count - 1) * $Fraction)
    return [double]$sorted[$index]
}

$required = @(
    'rows', 'tests', 'positives', 'new_generation',
    'validate_wall_s', 'identity_wall_s', 'rebind_wall_s',
    'initialize_wall_s', 'sieve_gpu_s', 'prp_gpu_s',
    'input_count_d2h_wall_s', 'native_output_d2h_wall_s',
    'execute_wall_s', 'stream_sync_wall_s', 'collect_wall_s',
    'publish_wall_s', 'total_wall_s'
)
$culture = [Globalization.CultureInfo]::InvariantCulture
$valid = [System.Collections.Generic.List[object]]::new()
$invalid = 0

foreach ($line in (Get-Content -LiteralPath $Path -Tail $TailLines)) {
    if (-not $line.StartsWith('CUDA_CRT_CAUSAL ')) {
        ++$invalid
        continue
    }
    $values = @{}
    $counts = @{}
    foreach ($match in [regex]::Matches(
            $line, '(?<key>[a-z0-9_]+)=(?<value>[^ ]+)')) {
        $key = $match.Groups['key'].Value
        $values[$key] = $match.Groups['value'].Value
        $counts[$key] = 1 + [int]$counts[$key]
    }
    $complete = $true
    foreach ($key in $required) {
        if (-not $values.ContainsKey($key) -or $counts[$key] -ne 1) {
            $complete = $false
            break
        }
    }
    if (-not $complete) {
        ++$invalid
        continue
    }
    try {
        $sample = [pscustomobject]@{
            rows = [int]$values.rows
            tests = [double]$values.tests
            positives = [double]$values.positives
            new_generation = [int]$values.new_generation
            validate = [double]::Parse($values.validate_wall_s, $culture)
            identity = [double]::Parse($values.identity_wall_s, $culture)
            rebind = [double]::Parse($values.rebind_wall_s, $culture)
            initialize = [double]::Parse($values.initialize_wall_s, $culture)
            sieve = [double]::Parse($values.sieve_gpu_s, $culture)
            prp = [double]::Parse($values.prp_gpu_s, $culture)
            input_d2h = [double]::Parse($values.input_count_d2h_wall_s, $culture)
            native_d2h = [double]::Parse($values.native_output_d2h_wall_s, $culture)
            execute = [double]::Parse($values.execute_wall_s, $culture)
            sync = [double]::Parse($values.stream_sync_wall_s, $culture)
            collect = [double]::Parse($values.collect_wall_s, $culture)
            publish = [double]::Parse($values.publish_wall_s, $culture)
            total = [double]::Parse($values.total_wall_s, $culture)
        }
        if ($sample.rows -ne 512 -or $sample.total -le 0.0 -or
            $sample.execute -lt 0.0 -or $sample.sieve -lt 0.0 -or
            $sample.prp -lt 0.0 -or
            $sample.execute + 0.002 -lt $sample.sieve + $sample.prp) {
            ++$invalid
            continue
        }
        $valid.Add($sample)
    } catch {
        ++$invalid
    }
}

$profiles = @()
foreach ($gpu in @('RTX3090', 'RTX3060')) {
    $group = @($valid | Where-Object {
        if ($gpu -eq 'RTX3090') { $_.prp -lt 0.030 }
        else { $_.prp -ge 0.030 }
    })
    $steady = @($group | Where-Object { $_.new_generation -eq 0 })
    $newGeneration = @($group | Where-Object { $_.new_generation -eq 1 })
    $medianTotal = Get-Median $steady.total
    $medianExecute = Get-Median $steady.execute
    $medianSieve = Get-Median $steady.sieve
    $medianPrp = Get-Median $steady.prp
    $medianOther = Get-Median @($steady | ForEach-Object {
        [math]::Max(0.0, $_.execute - $_.sieve - $_.prp)
    })
    $profiles += [pscustomobject]@{
        gpu = $gpu
        samples = $steady.Count
        median_ms = [ordered]@{
            validate = 1000.0 * (Get-Median $steady.validate)
            identity = 1000.0 * (Get-Median $steady.identity)
            sieve_gpu = 1000.0 * $medianSieve
            prp_gpu = 1000.0 * $medianPrp
            execute_other_exclusive = 1000.0 * $medianOther
            execute_wall = 1000.0 * $medianExecute
            input_d2h_wait_envelope = 1000.0 * (Get-Median $steady.input_d2h)
            stream_sync = 1000.0 * (Get-Median $steady.sync)
            collect = 1000.0 * (Get-Median $steady.collect)
            publish = 1000.0 * (Get-Median $steady.publish)
            total = 1000.0 * $medianTotal
            new_generation_rebind = 1000.0 * (Get-Median $newGeneration.rebind)
        }
        median_work = [ordered]@{
            tests_per_batch = Get-Median $steady.tests
            tests_per_row = (Get-Median $steady.tests) / 512.0
            positives_per_batch = Get-Median $steady.positives
        }
        share_percent = [ordered]@{
            sieve_gpu = if ($medianTotal -gt 0) { 100.0 * $medianSieve / $medianTotal } else { 0.0 }
            prp_gpu = if ($medianTotal -gt 0) { 100.0 * $medianPrp / $medianTotal } else { 0.0 }
            execute_other_exclusive = if ($medianTotal -gt 0) { 100.0 * $medianOther / $medianTotal } else { 0.0 }
        }
        total_p05_ms = 1000.0 * (Get-Percentile $steady.total 0.05)
        total_p95_ms = 1000.0 * (Get-Percentile $steady.total 0.95)
    }
}

$file = Get-Item -LiteralPath $Path
[ordered]@{
    schema = 'gapminer-crt-causal-profile-analysis-v1'
    path = $file.FullName
    bytes = $file.Length
    tail_lines_requested = $TailLines
    valid_samples = $valid.Count
    invalid_or_interleaved_lines = $invalid
    clustering_rule = 'PRP GPU <30 ms => RTX3090; otherwise RTX3060'
    profiles = $profiles
} | ConvertTo-Json -Depth 8 -Compress
