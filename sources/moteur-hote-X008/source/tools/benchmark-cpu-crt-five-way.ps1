param(
    [ValidateSet(129, 512, 1024)]
    [int]$Shift,
    [ValidateRange(3, 300)]
    [int]$Seconds = 4,
    [ValidateRange(3, 30)]
    [int]$Runs = 3,
    [ValidateRange(0, 60)]
    [int]$WarmupSeconds = 2
)

$ErrorActionPreference = 'Stop'
$repoRoot = Split-Path -Parent $PSScriptRoot
$workspaceRoot = Split-Path -Parent $repoRoot
$env:PATH = (Join-Path $workspaceRoot 'toolchain\msys64\ucrt64\bin') +
    ';' + $env:PATH

$officialExe = Join-Path $repoRoot `
    'release\GapMiner-CPU-CRT-comparison-2026-07-27\official\cpu-crt-reference-bench.exe'
$r2Root = Join-Path $repoRoot `
    'release\GapMiner-CPU-CRT-dev-checkpoint-2026-07-28\UPGRADED-CPU-CRT'
$r2Exe = Join-Path $r2Root 'cpu-crt-bench.exe'
$r3Root = Join-Path $repoRoot `
    'release\GapMiner-CPU-CRT-r3-2026-07-28\REVISION-3'
$r3Exe = Join-Path $r3Root 'cpu-crt-bench.exe'
$currentExe = Join-Path $repoRoot 'bin\cpu-crt-bench.exe'

$profiles = @{
    129 = @{
        officialCrt = Join-Path $workspaceRoot `
            'GapMiner-crt-rev5.1-baseline\crt\crt-22m-128s.txt'
        communityCrt = Join-Path $workspaceRoot `
            'GapcoinStuff\crtwizz\crtwizz-m22\crt-22m-0128s-benxy031.txt'
        r2Crt = Join-Path $r2Root 'crt\crt-22m-128s-next.txt'
        r3Crt = Join-Path $r3Root 'crt\crt-22m-128s-next.txt'
        currentCrt = Join-Path $repoRoot 'crt\crt-22m-129s-auto-best.txt'
        officialSieve = 5000
        r2Sieve = 65536
        currentSieve = 2048
        r2Fermat = 4
        r3Sieve = 65536
        r3Fermat = 4
        r3Producers = 4
        r3Batch = 256
        r3Backend = 'gmp'
        currentFermat = 4
        r2Producers = 4
        currentProducers = 4
        currentBatch = 256
        currentBackend = 'avx512-ifma'
        currentPrpFilter = 'fermat'
        currentEventThreshold = 32
    }
    512 = @{
        officialCrt = Join-Path $workspaceRoot `
            'GapMiner-crt-rev5.1-baseline\crt\crt-22m-512s.txt'
        communityCrt = Join-Path $workspaceRoot `
            'GapcoinStuff\crtwizz\crtwizz-m22\crt-22m-0512s-pdazzl.txt'
        r2Crt = Join-Path $r2Root 'crt\crt-22m-512s-auto.txt'
        r3Crt = Join-Path $r3Root 'crt\crt-22m-512s-auto.txt'
        currentCrt = Join-Path $repoRoot 'crt\crt-22m-512s-next.txt'
        officialSieve = 32000
        r2Sieve = 512000
        r2Fermat = 5
        r3Sieve = 98304
        r3Fermat = 5
        r3Producers = 3
        r3Batch = 128
        r3Backend = 'openssl'
        currentFermat = 6
        r2Producers = 3
        currentProducers = 2
        currentSieve = 98304
        currentBatch = 256
        currentBackend = 'avx512-ifma'
        currentPrpFilter = 'euler'
        currentEventThreshold = 16
    }
    1024 = @{
        officialCrt = Join-Path $workspaceRoot `
            'GapMiner-crt-rev5.1-baseline\crt\crt-22m-1024s.txt'
        communityCrt = Join-Path $workspaceRoot `
            'GapcoinStuff\crtwizz\crtwizz-m22\crt-22m-1024s-pdazzl.txt'
        r2Crt = Join-Path $r2Root 'crt\crt-22m-1024s-next.txt'
        r3Crt = Join-Path $r3Root 'crt\crt-22m-1024s-next.txt'
        currentCrt = Join-Path $repoRoot 'crt\crt-22m-1024s-auto-best.txt'
        officialSieve = 131072
        r2Sieve = 1500000
        currentSieve = 1536000
        r2Fermat = 6
        r3Sieve = 749568
        r3Fermat = 6
        r3Producers = 2
        r3Batch = 256
        r3Backend = 'openssl'
        currentFermat = 6
        r2Producers = 2
        currentProducers = 2
        currentBatch = 64
        currentBackend = 'avx512-ifma'
        currentPrpFilter = 'fermat'
        currentEventThreshold = 32
    }
}

function Assert-File([string]$Path) {
    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) {
        throw "Required file is missing: $Path"
    }
}

function Parse-Summary([string]$Line) {
    $values = @{}
    foreach ($match in [regex]::Matches(
            $Line, '(?<key>[A-Za-z][A-Za-z0-9_]*)=(?<value>[^\s]+)')) {
        $values[$match.Groups['key'].Value] =
            $match.Groups['value'].Value
    }
    if (-not $values.ContainsKey('mining_pps_mean')) {
        throw "Benchmark summary has no mining_pps_mean field: $Line"
    }
    return $values
}

function As-Double([string]$Value) {
    return [double]::Parse(
        $Value,
        [Globalization.NumberStyles]::Float,
        [Globalization.CultureInfo]::InvariantCulture)
}

function Build-Arguments(
    [int]$SelectedShift,
    [string]$Crt,
    [int]$SievePrimes,
    [int]$FermatThreads,
    [int]$ProducerThreads,
    [ValidateSet('legacy', 'r2', 'r3', 'current')]
    [string]$Kind,
    [string]$FermatBackend = 'gmp',
    [int]$BatchRows = 64,
    [int]$EventThreshold = 32,
    [string]$PrpFilter = 'fermat'
) {
    $modern = $Kind -ne 'legacy'
    $arguments = @(
        '--shift', "$SelectedShift",
        '--crt', $Crt,
        '--sieve-primes', "$SievePrimes",
        '--fermat-threads', "$FermatThreads",
        '--producer-threads', "$ProducerThreads",
        '--queue-limit', $(if ($modern) { '10000' } else { '1000000' }),
        '--seconds', "$Seconds",
        '--target-merit', '22',
        '--crt-sieve', $(if ($modern) { 'combined' } else { 'scalar' }),
        '--crt-queue-policy', $(if ($modern) { 'topk' } else { 'legacy' }),
        '--crt-events', $(if ($modern) { 'stateful' } else { 'stateless' })
    )
    if ($modern) {
        $arguments += @('--crt-batch-rows', "$BatchRows")
    }
    if ($Kind -eq 'r3' -or $Kind -eq 'current') {
        $arguments += @('--fermat-backend', $FermatBackend)
    }
    if ($Kind -eq 'current') {
        $arguments += @('--crt-event-threshold', "$EventThreshold")
        $arguments += @('--prp-filter', $PrpFilter)
    }
    return $arguments
}

$profile = $profiles[$Shift]
$definitions = @{
    official = @{
        executable = $officialExe
        crt = $profile.officialCrt
        arguments = Build-Arguments $Shift $profile.officialCrt `
            $profile.officialSieve 7 1 'legacy'
    }
    community = @{
        executable = $officialExe
        crt = $profile.communityCrt
        arguments = Build-Arguments $Shift $profile.communityCrt `
            $profile.officialSieve 7 1 'legacy'
    }
    r2 = @{
        executable = $r2Exe
        crt = $profile.r2Crt
        arguments = Build-Arguments $Shift $profile.r2Crt `
            $profile.r2Sieve $profile.r2Fermat `
            $profile.r2Producers 'r2'
    }
    r3 = @{
        executable = $r3Exe
        crt = $profile.r3Crt
        arguments = Build-Arguments $Shift $profile.r3Crt `
            $profile.r3Sieve $profile.r3Fermat `
            $profile.r3Producers 'r3' $profile.r3Backend `
            $profile.r3Batch
    }
    current = @{
        executable = $currentExe
        crt = $profile.currentCrt
        arguments = Build-Arguments $Shift $profile.currentCrt `
            $profile.currentSieve $profile.currentFermat `
            $profile.currentProducers 'current' $profile.currentBackend `
            $profile.currentBatch $profile.currentEventThreshold `
            $profile.currentPrpFilter
    }
}

Assert-File $officialExe
Assert-File $r2Exe
Assert-File $r3Exe
Assert-File $currentExe
foreach ($definition in $definitions.Values) {
    Assert-File $definition.crt
}

$balancedOrders = @(
    @('official', 'community', 'r2', 'r3', 'current'),
    @('community', 'r2', 'r3', 'current', 'official'),
    @('r2', 'r3', 'current', 'official', 'community'),
    @('r3', 'current', 'official', 'community', 'r2'),
    @('current', 'official', 'community', 'r2', 'r3')
)
$samples = @{
    official = @()
    community = @()
    r2 = @()
    r3 = @()
    current = @()
}

if ($WarmupSeconds -gt 0) {
    foreach ($name in @('official', 'community', 'r2', 'r3', 'current')) {
        $definition = $definitions[$name]
        $warmupArguments = @($definition.arguments)
        $secondsIndex = [Array]::IndexOf($warmupArguments, '--seconds')
        $warmupArguments[$secondsIndex + 1] = "$WarmupSeconds"
        Write-Host (
            'shift={0} version={1} warmup_seconds={2}' -f
            $Shift, $name, $WarmupSeconds)
        $null = & $definition.executable $warmupArguments 2>&1
        if ($LASTEXITCODE -ne 0) {
            throw "$name warm-up failed with exit code $LASTEXITCODE"
        }
    }
}

for ($round = 0; $round -lt $Runs; ++$round) {
    $order = $balancedOrders[$round % $balancedOrders.Count]
    foreach ($name in $order) {
        $definition = $definitions[$name]
        $output = & $definition.executable $definition.arguments 2>&1
        if ($LASTEXITCODE -ne 0) {
            throw "$name benchmark failed with exit code $LASTEXITCODE"
        }
        $line = $output |
            Where-Object { $_ -match 'mining_pps_mean=' } |
            Select-Object -Last 1
        if (-not $line) {
            throw "$name benchmark produced no summary"
        }
        $parsed = Parse-Summary $line
        $sample = [ordered]@{
            version = $name
            round = $round + 1
            mining_pps_total = As-Double $parsed['mining_pps_mean']
            model_hazard_per_second = As-Double $parsed['model_hazard_s']
            physical_fermat_per_second =
                As-Double $parsed['primality_tests_s']
            intervals_per_second = As-Double $parsed['intervals_s']
            raw_summary = [string]$line
        }
        $samples[$name] += [pscustomobject]$sample
        Write-Host (
            'shift={0} round={1} version={2} mining_pps_total={3:N0}' -f
            $Shift, ($round + 1), $name, $sample.mining_pps_total)
    }
}

$statistics = [ordered]@{}
foreach ($name in @('official', 'community', 'r2', 'r3', 'current')) {
    $pps = @($samples[$name] | ForEach-Object { $_.mining_pps_total })
    $hazards = @(
        $samples[$name] | ForEach-Object { $_.model_hazard_per_second })
    $fermat = @(
        $samples[$name] | ForEach-Object { $_.physical_fermat_per_second })
    $intervals = @(
        $samples[$name] | ForEach-Object { $_.intervals_per_second })
    $mean = ($pps | Measure-Object -Average).Average
    $sumSquares = ($pps | ForEach-Object {
            ($_ - $mean) * ($_ - $mean)
        } | Measure-Object -Sum).Sum
    $standardDeviation = [Math]::Sqrt($sumSquares / $pps.Count)
    $statistics[$name] = [ordered]@{
        mining_pps_total_mean = $mean
        mining_pps_total_cv_percent = 100.0 * $standardDeviation / $mean
        model_hazard_per_second_mean =
            ($hazards | Measure-Object -Average).Average
        physical_fermat_per_second_mean =
            ($fermat | Measure-Object -Average).Average
        intervals_per_second_mean =
            ($intervals | Measure-Object -Average).Average
        samples = $samples[$name]
    }
}

$officialMean = $statistics.official.mining_pps_total_mean
$communityMean = $statistics.community.mining_pps_total_mean
$r2Mean = $statistics.r2.mining_pps_total_mean
$r3Mean = $statistics.r3.mining_pps_total_mean
$currentMean = $statistics.current.mining_pps_total_mean
$result = [ordered]@{
    schema = 'gapminer.cpu-crt.five-way-benchmark.v2'
    timestamp_utc = [DateTime]::UtcNow.ToString('o')
    shift = $Shift
    target_merit = 22
    seconds_per_run = $Seconds
    runs_per_version = $Runs
    warmup_seconds_per_version = $WarmupSeconds
    metric = 'mining_pps_total'
    machine = [ordered]@{
        processor = (Get-CimInstance Win32_Processor |
            Select-Object -First 1 -ExpandProperty Name).Trim()
        logical_processors =
            (Get-CimInstance Win32_ComputerSystem).NumberOfLogicalProcessors
        battery = Get-CimInstance Win32_Battery |
            Select-Object BatteryStatus, EstimatedChargeRemaining
    }
    artifacts = [ordered]@{
        official_executable_sha256 =
            (Get-FileHash -LiteralPath $officialExe -Algorithm SHA256).Hash
        r2_executable_sha256 =
            (Get-FileHash -LiteralPath $r2Exe -Algorithm SHA256).Hash
        r3_executable_sha256 =
            (Get-FileHash -LiteralPath $r3Exe -Algorithm SHA256).Hash
        current_executable_sha256 =
            (Get-FileHash -LiteralPath $currentExe -Algorithm SHA256).Hash
        official_crt_sha256 =
            (Get-FileHash -LiteralPath $profile.officialCrt -Algorithm SHA256).Hash
        community_crt_sha256 =
            (Get-FileHash -LiteralPath $profile.communityCrt -Algorithm SHA256).Hash
        r2_crt_sha256 =
            (Get-FileHash -LiteralPath $profile.r2Crt -Algorithm SHA256).Hash
        r3_crt_sha256 =
            (Get-FileHash -LiteralPath $profile.r3Crt -Algorithm SHA256).Hash
        current_crt_sha256 =
            (Get-FileHash -LiteralPath $profile.currentCrt -Algorithm SHA256).Hash
    }
    statistics = $statistics
    gains = [ordered]@{
        current_vs_official_mining_pps_percent =
            100.0 * ($currentMean / $officialMean - 1.0)
        current_vs_community_mining_pps_percent =
            100.0 * ($currentMean / $communityMean - 1.0)
        current_vs_r2_mining_pps_percent =
            100.0 * ($currentMean / $r2Mean - 1.0)
        current_vs_r3_mining_pps_percent =
            100.0 * ($currentMean / $r3Mean - 1.0)
        current_vs_r3_physical_fermat_percent =
            100.0 * (
                $statistics.current.physical_fermat_per_second_mean /
                $statistics.r3.physical_fermat_per_second_mean - 1.0)
        current_vs_r3_intervals_percent =
            100.0 * (
                $statistics.current.intervals_per_second_mean /
                $statistics.r3.intervals_per_second_mean - 1.0)
        current_vs_r3_hazard_percent =
            100.0 * (
                $statistics.current.model_hazard_per_second_mean /
                $statistics.r3.model_hazard_per_second_mean - 1.0)
    }
}

$resultDirectory = Join-Path $repoRoot 'docs\benchmark-results'
New-Item -ItemType Directory -Path $resultDirectory -Force | Out-Null
$resultPath = Join-Path $resultDirectory (
    'cpu-crt-five-way-shift-{0}-{1}.json' -f
    $Shift, [DateTime]::UtcNow.ToString('yyyyMMdd-HHmmss'))
$result | ConvertTo-Json -Depth 8 |
    Set-Content -LiteralPath $resultPath -Encoding UTF8

Write-Host ''
Write-Host ('OFFICIAL mining PPS total mean:  {0:N0}' -f $officialMean)
Write-Host ('COMMUNITY mining PPS total mean: {0:N0}' -f $communityMean)
Write-Host ('R2 mining PPS total mean:        {0:N0}' -f $r2Mean)
Write-Host ('R3 mining PPS total mean:        {0:N0}' -f $r3Mean)
Write-Host ('CURRENT mining PPS total mean:   {0:N0}' -f $currentMean)
Write-Host (
    'CURRENT vs OFFICIAL mining PPS total:  {0:+0.00;-0.00;0.00} %' -f
    $result.gains.current_vs_official_mining_pps_percent)
Write-Host (
    'CURRENT vs COMMUNITY mining PPS total: {0:+0.00;-0.00;0.00} %' -f
    $result.gains.current_vs_community_mining_pps_percent)
Write-Host (
    'CURRENT vs R2 mining PPS total:        {0:+0.00;-0.00;0.00} %' -f
    $result.gains.current_vs_r2_mining_pps_percent)
Write-Host (
    'CURRENT vs R3 Model PPS:                {0:+0.00;-0.00;0.00} %' -f
    $result.gains.current_vs_r3_mining_pps_percent)
Write-Host (
    'CURRENT vs R3 physical Fermat tests/s:  {0:+0.00;-0.00;0.00} %' -f
    $result.gains.current_vs_r3_physical_fermat_percent)
Write-Host (
    'CURRENT vs R3 physical intervals/s:     {0:+0.00;-0.00;0.00} %' -f
    $result.gains.current_vs_r3_intervals_percent)
Write-Host (
    'CURRENT vs R3 model hazard/s:           {0:+0.00;-0.00;0.00} %' -f
    $result.gains.current_vs_r3_hazard_percent)
Write-Host "JSON result: $resultPath"
