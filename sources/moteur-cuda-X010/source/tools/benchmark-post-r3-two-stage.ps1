param(
    [ValidateRange(3, 60)]
    [int]$Seconds = 5,
    [ValidateRange(2, 12)]
    [int]$RunsPerVersion = 4,
    [ValidateRange(128, 1000000)]
    [int]$PrefilterPrimes = 32768,
    [ValidateRange(1, 100)]
    [int]$KeepPercent = 10,
    [ValidateSet('two-stage', 'plain')]
    [string]$CandidateMode = 'two-stage',
    [string]$CandidateExecutable = 'bin\cpu-crt-bench.exe',
    [string]$CandidateLabel = 'two-stage',
    [string[]]$CandidateExtraArgs = @(),
    [ValidateRange(1, 255)]
    [int]$CandidateProducerThreads = 3,
    [ValidateRange(1, 255)]
    [int]$CandidateFermatThreads = 5,
    [ValidateRange(128, 10000000)]
    [int]$CandidateSievePrimes = 98304,
    [ValidateRange(8, 1024)]
    [int]$CandidateBatchRows = 128
)

$ErrorActionPreference = 'Stop'
$repoRoot = Split-Path -Parent $PSScriptRoot
$workspaceRoot = Split-Path -Parent $repoRoot
$env:PATH = (Join-Path $workspaceRoot 'toolchain\msys64\ucrt64\bin') +
    ';' + $env:PATH

$r3Exe = Join-Path $repoRoot `
    'release\GapMiner-CPU-CRT-r3-2026-07-28\REVISION-3\cpu-crt-bench.exe'
$experimentalExe =
    if ([System.IO.Path]::IsPathRooted($CandidateExecutable)) {
        $CandidateExecutable
    } else {
        Join-Path $repoRoot $CandidateExecutable
    }
$crt = Join-Path $repoRoot 'crt\crt-22m-512s-auto.txt'

foreach ($path in @($r3Exe, $experimentalExe, $crt)) {
    if (-not (Test-Path -LiteralPath $path -PathType Leaf)) {
        throw "Missing benchmark input: $path"
    }
}

$common = @(
    '--shift', '512',
    '--crt', $crt,
    '--queue-limit', '10000',
    '--seconds', "$Seconds",
    '--target-merit', '22',
    '--crt-sieve', 'combined',
    '--crt-queue-policy', 'topk',
    '--crt-events', 'stateful',
    '--fermat-backend', 'openssl'
)

function Parse-Summary([string]$Line) {
    $values = @{}
    foreach ($match in [regex]::Matches(
            $Line, '(?<key>[A-Za-z][A-Za-z0-9_]*)=(?<value>[^\s]+)')) {
        $values[$match.Groups['key'].Value] =
            $match.Groups['value'].Value
    }
    if (-not $values.ContainsKey('mining_pps_mean')) {
        throw "Benchmark summary is missing mining_pps_mean: $Line"
    }
    return $values
}

function Run-One([string]$Label, [string]$Executable) {
    $arguments = @($common)
    if ($Label -eq 'r3') {
        $arguments += @(
            '--fermat-threads', '5',
            '--producer-threads', '3',
            '--sieve-primes', '98304',
            '--crt-batch-rows', '128'
        )
    } else {
        $arguments += @(
            '--fermat-threads', "$CandidateFermatThreads",
            '--producer-threads', "$CandidateProducerThreads",
            '--sieve-primes', "$CandidateSievePrimes",
            '--crt-batch-rows', "$CandidateBatchRows"
        )
    }
    if ($Label -eq $CandidateLabel -and
        $CandidateMode -eq 'two-stage') {
        $arguments += @(
            '--crt-prefilter-primes', "$PrefilterPrimes",
            '--crt-keep-percent', "$KeepPercent"
        )
    }
    if ($Label -eq $CandidateLabel -and
        $CandidateExtraArgs.Count -ne 0) {
        $arguments += $CandidateExtraArgs
    }
    $output = @(& $Executable @arguments)
    if ($LASTEXITCODE -ne 0) {
        throw "$Label benchmark exited with $LASTEXITCODE"
    }
    $values = Parse-Summary $output[-1]
    return [pscustomobject]@{
        version = $Label
        mining_pps = [double]$values['mining_pps_mean']
        hazard_s = [double]$values['model_hazard_s']
        fermat_s = [double]$values['primality_tests_s']
        intervals_s = [double]$values['intervals_s']
        queue = [uint64]$values['queue']
    }
}

function Get-Stats($Items, [string]$Field) {
    $values = @($Items | ForEach-Object { [double]$_.$Field })
    $mean = ($values | Measure-Object -Average).Average
    $squares = @($values | ForEach-Object {
        ($_ - $mean) * ($_ - $mean)
    })
    $variance = ($squares | Measure-Object -Average).Average
    return [pscustomobject]@{
        mean = $mean
        cv_percent = 100.0 * [math]::Sqrt($variance) / $mean
    }
}

$sequence = @()
for ($pair = 0; $pair -lt $RunsPerVersion; ++$pair) {
    if (($pair % 2) -eq 0) {
        $sequence += @('r3', $CandidateLabel)
    } else {
        $sequence += @($CandidateLabel, 'r3')
    }
}

$results = foreach ($label in $sequence) {
    Run-One $label $(if ($label -eq 'r3') {
        $r3Exe
    } else {
        $experimentalExe
    })
}

$results | Format-Table version,
    @{n='PPS';e={'{0:N0}' -f $_.mining_pps}},
    @{n='Hazard/s';e={'{0:E4}' -f $_.hazard_s}},
    @{n='Fermat/s';e={'{0:N0}' -f $_.fermat_s}},
    @{n='Intervals/s';e={'{0:N1}' -f $_.intervals_s}},
    queue -AutoSize

$r3 = @($results | Where-Object version -eq 'r3')
$twoStage = @($results | Where-Object version -eq $CandidateLabel)
$r3Pps = Get-Stats $r3 'mining_pps'
$twoStagePps = Get-Stats $twoStage 'mining_pps'
$r3Hazard = Get-Stats $r3 'hazard_s'
$twoStageHazard = Get-Stats $twoStage 'hazard_s'
$r3Physical = Get-Stats $r3 'fermat_s'
$twoStagePhysical = Get-Stats $twoStage 'fermat_s'
$r3Intervals = Get-Stats $r3 'intervals_s'
$twoStageIntervals = Get-Stats $twoStage 'intervals_s'

[pscustomobject]@{
    seconds_per_run = $Seconds
    runs_per_version = $RunsPerVersion
    prefilter_primes = $PrefilterPrimes
    keep_percent = $KeepPercent
    r3_pps_mean = [math]::Round($r3Pps.mean)
    r3_pps_cv_percent = [math]::Round($r3Pps.cv_percent, 2)
    two_stage_pps_mean = [math]::Round($twoStagePps.mean)
    two_stage_pps_cv_percent =
        [math]::Round($twoStagePps.cv_percent, 2)
    pps_gain_percent =
        [math]::Round(100.0 *
            ($twoStagePps.mean / $r3Pps.mean - 1.0), 2)
    hazard_gain_percent =
        [math]::Round(100.0 *
            ($twoStageHazard.mean / $r3Hazard.mean - 1.0), 2)
    physical_fermat_tests_s_r3 =
        [math]::Round($r3Physical.mean)
    physical_fermat_tests_s_candidate =
        [math]::Round($twoStagePhysical.mean)
    physical_fermat_gain_percent =
        [math]::Round(100.0 *
            ($twoStagePhysical.mean / $r3Physical.mean - 1.0), 2)
    intervals_tested_s_r3 =
        [math]::Round($r3Intervals.mean, 1)
    intervals_tested_s_candidate =
        [math]::Round($twoStageIntervals.mean, 1)
    intervals_tested_gain_percent =
        [math]::Round(100.0 *
            ($twoStageIntervals.mean / $r3Intervals.mean - 1.0), 2)
} | Format-List
