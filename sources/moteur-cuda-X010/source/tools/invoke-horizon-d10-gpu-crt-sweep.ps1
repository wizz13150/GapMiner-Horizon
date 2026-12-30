[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)][string]$BenchExe,
    [Parameter(Mandatory = $true)][string]$CrtFile,
    [Parameter(Mandatory = $true)]
    [ValidatePattern('^GPU-[0-9A-Fa-f]{8}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{12}$')]
    [string]$GpuUuid,
    [Parameter(Mandatory = $true)][string]$OutputRoot,
    [Parameter(Mandatory = $true)][ValidateRange(14, 1024)][int]$Shift,
    [Parameter(Mandatory = $true)][ValidateRange(1, 4096)][int[]]$Hazards,
    [ValidateRange(20, 30)][int]$WarmupSeconds = 20,
    [ValidateRange(20, 30)][int]$MeasureSeconds = 20,
    [ValidateRange(20, 60)][int]$ChildTimeoutSeconds = 60,
    [ValidateRange(1, 50000000)][int]$SievePrimes = 1000000,
    [ValidateSet(4, 8)][int]$CgbnTpi = 8,
    [ValidateSet('cgbn', 'cgbn-sos', 'cgbn-window', 'cgbn-sliding')]
    [string]$FermatCore = 'cgbn-window',
    [ValidateRange(4, 6)][int]$FermatWindowBits = 5,
    [ValidateSet('window', 'combined')][string]$SieveCore = 'combined',
    [ValidateRange(1, 256)][int]$CrtTailRound = 32,
    [ValidateRange(1, 4096)][int]$VerifySamples = 256,
    [ValidateRange(0.01, 65535.0)][double]$TargetMerit = 22.0,
    [ValidatePattern('^[0-9A-Fa-f]{64}$')]
    [string]$HashHex = '0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef',
    [Parameter(Mandatory = $true)][ValidatePattern('^[0-9A-Fa-f]{64}$')]
    [string]$ExpectedBenchSha256,
    [Parameter(Mandatory = $true)][ValidatePattern('^[0-9A-Fa-f]{64}$')]
    [string]$ExpectedCrtSha256
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

function Normalize-Sha256([string]$Value) {
    if ([string]::IsNullOrWhiteSpace($Value)) { return '' }
    $normalized = $Value.Trim().ToUpperInvariant()
    if ($normalized -notmatch '^[0-9A-F]{64}$') {
        throw "Invalid SHA-256: $Value"
    }
    return $normalized
}

function Normalize-GpuUuid([string]$Value) {
    $normalized = $Value.Trim().ToLowerInvariant()
    if ($normalized.StartsWith('gpu-')) { $normalized = $normalized.Substring(4) }
    $normalized = $normalized.Replace('-', '')
    if ($normalized -notmatch '^[0-9a-f]{32}$') {
        throw "Invalid NVIDIA GPU UUID: $Value"
    }
    return $normalized
}

function Write-ExclusiveUtf8([string]$Path, [string]$Text) {
    $utf8 = New-Object System.Text.UTF8Encoding($false)
    $bytes = $utf8.GetBytes($Text)
    $stream = New-Object System.IO.FileStream(
        $Path,
        [System.IO.FileMode]::CreateNew,
        [System.IO.FileAccess]::Write,
        [System.IO.FileShare]::Read)
    try {
        $stream.Write($bytes, 0, $bytes.Length)
        $stream.Flush($true)
    }
    finally {
        $stream.Dispose()
    }
}

function Get-FileSha256([string]$Path) {
    return (Get-FileHash -Algorithm SHA256 -LiteralPath $Path).Hash.ToUpperInvariant()
}

function Quote-Argument([string]$Value) {
    if ($Value -notmatch '[\s"]') { return $Value }
    return '"' + ($Value -replace '(\\*)"', '$1$1\"' -replace '(\\+)$', '$1$1') + '"'
}

function Join-Arguments([string[]]$Values) {
    return (($Values | ForEach-Object { Quote-Argument $_ }) -join ' ')
}

function Get-TargetComputeProcesses([string]$NvidiaSmi, [string]$TargetUuid) {
    $rows = & $NvidiaSmi '--query-compute-apps=gpu_uuid,pid,process_name' '--format=csv,noheader,nounits' 2>$null
    if ($LASTEXITCODE -ne 0) {
        throw 'nvidia-smi compute-process query failed'
    }
    $target = Normalize-GpuUuid $TargetUuid
    $matches = @()
    foreach ($row in @($rows)) {
        if ([string]::IsNullOrWhiteSpace($row)) { continue }
        if ($row.Trim() -match '^(No running processes found|N/A)$') { continue }
        $columns = $row -split ',', 3
        if ($columns.Count -ne 3) {
            throw "Malformed nvidia-smi compute-process row: $row"
        }
        $rowUuid = Normalize-GpuUuid $columns[0]
        if ($rowUuid -eq $target) {
            $pidValue = 0
            if (-not [int]::TryParse($columns[1].Trim(), [ref]$pidValue) -or $pidValue -le 0) {
                throw "Malformed nvidia-smi compute PID: $row"
            }
            $matches += [pscustomobject]@{
                pid = $pidValue
                process_name = $columns[2].Trim()
            }
        }
    }
    return @($matches)
}

function Assert-ComputeProcessLog(
        [string]$Path,
        [string]$TargetUuid,
        [int]$AllowedPid,
        [int]$MinimumSightings) {
    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) {
        throw 'Compute-process sampler produced no log'
    }
    $target = Normalize-GpuUuid $TargetUuid
    $allowedSightings = 0
    foreach ($row in Get-Content -LiteralPath $Path) {
        if ([string]::IsNullOrWhiteSpace($row)) { continue }
        if ($row.Trim() -match '^(No running processes found|N/A)$') { continue }
        $columns = $row -split ',', 3
        if ($columns.Count -ne 3) {
            throw "Malformed continuous compute-process row: $row"
        }
        $rowUuid = Normalize-GpuUuid $columns[0]
        $pidValue = 0
        if (-not [int]::TryParse($columns[1].Trim(), [ref]$pidValue) -or $pidValue -le 0) {
            throw "Malformed continuous compute PID: $row"
        }
        if ($rowUuid -ne $target) { continue }
        if ($pidValue -ne $AllowedPid) {
            throw "Foreign compute PID $pidValue appeared on target GPU"
        }
        ++$allowedSightings
    }
    if ($allowedSightings -lt $MinimumSightings) {
        throw "Compute-process sampler saw the benchmark only $allowedSightings times; required $MinimumSightings"
    }
    return $allowedSightings
}

function Read-Telemetry(
        [string]$Path,
        [datetime]$StartUtc,
        [datetime]$EndUtc,
        [string]$TargetUuid) {
    $samples = @()
    $target = Normalize-GpuUuid $TargetUuid
    if (-not (Test-Path -LiteralPath $Path)) { return @() }
    foreach ($line in Get-Content -LiteralPath $Path) {
        if ([string]::IsNullOrWhiteSpace($line)) { continue }
        $parts = $line -split ','
        if ($parts.Count -ne 10) { continue }
        $stamp = [datetime]::MinValue
        $formats = @('yyyy/MM/dd HH:mm:ss.fff', 'yyyy/MM/dd HH:mm:ss')
        if (-not [datetime]::TryParseExact(
                $parts[0].Trim(),
                $formats,
                [Globalization.CultureInfo]::InvariantCulture,
                [Globalization.DateTimeStyles]::AssumeLocal,
                [ref]$stamp)) { continue }
        $utc = $stamp.ToUniversalTime()
        if ($utc -lt $StartUtc -or $utc -gt $EndUtc) { continue }
        $numbers = @()
        $ok = $true
        for ($index = 2; $index -lt 10; ++$index) {
            $number = 0.0
            if (-not [double]::TryParse(
                    $parts[$index].Trim(),
                    [Globalization.NumberStyles]::Float,
                    [Globalization.CultureInfo]::InvariantCulture,
                    [ref]$number)) {
                $ok = $false
                break
            }
            $numbers += $number
        }
        if (-not $ok) { continue }
        if ((Normalize-GpuUuid $parts[1]) -ne $target) {
            throw "Telemetry row belongs to a foreign GPU: $line"
        }
        $samples += [pscustomobject]@{
            utc = $utc
            uuid = $parts[1].Trim()
            gpu_util_percent = $numbers[0]
            memory_util_percent = $numbers[1]
            power_w = $numbers[2]
            power_limit_w = $numbers[3]
            graphics_clock_mhz = $numbers[4]
            memory_clock_mhz = $numbers[5]
            temperature_c = $numbers[6]
            memory_used_mib = $numbers[7]
        }
    }
    return @($samples | Sort-Object utc)
}

function Mean-Value($Rows, [string]$Name) {
    if ($Rows.Count -eq 0) { return $null }
    return [double](($Rows | Measure-Object -Property $Name -Average).Average)
}

function Max-Value($Rows, [string]$Name) {
    if ($Rows.Count -eq 0) { return $null }
    return [double](($Rows | Measure-Object -Property $Name -Maximum).Maximum)
}

function Integrate-Power($Rows) {
    if ($Rows.Count -lt 2) {
        return [pscustomobject]@{ joules = $null; covered_seconds = 0.0 }
    }
    $joules = 0.0
    $covered = 0.0
    for ($index = 1; $index -lt $Rows.Count; ++$index) {
        $seconds = ($Rows[$index].utc - $Rows[$index - 1].utc).TotalSeconds
        if ($seconds -le 0.0 -or $seconds -gt 3.0) { continue }
        $joules += 0.5 * ($Rows[$index - 1].power_w + $Rows[$index].power_w) * $seconds
        $covered += $seconds
    }
    return [pscustomobject]@{ joules = $joules; covered_seconds = $covered }
}

if ($WarmupSeconds -lt 20 -or $MeasureSeconds -lt 20) {
    throw 'Every physical candidate requires at least 20 seconds warmup and 20 seconds measurement'
}
if ($ChildTimeoutSeconds -gt 60) {
    throw 'Child timeout must not exceed 60 seconds'
}
if (($WarmupSeconds + $MeasureSeconds) -ge $ChildTimeoutSeconds) {
    throw 'Child timeout must leave time for initialization and exact verification'
}
if ($Hazards.Count -eq 0 -or $Hazards.Count -gt 12) {
    throw 'Hazards must contain 1 through 12 explicit candidates'
}
if ((Test-Path -LiteralPath $OutputRoot)) {
    throw "OutputRoot already exists: $OutputRoot"
}
foreach ($required in @($BenchExe, $CrtFile)) {
    if (-not (Test-Path -LiteralPath $required -PathType Leaf)) {
        throw "Required file is missing: $required"
    }
}

$benchSha = Get-FileSha256 $BenchExe
$crtSha = Get-FileSha256 $CrtFile
$controllerSha = Get-FileSha256 $PSCommandPath
$expectedBench = Normalize-Sha256 $ExpectedBenchSha256
$expectedCrt = Normalize-Sha256 $ExpectedCrtSha256
if ($benchSha -ne $expectedBench) {
    throw "Benchmark hash mismatch: $benchSha"
}
if ($crtSha -ne $expectedCrt) {
    throw "CRT hash mismatch: $crtSha"
}

$nvidiaSmi = (Get-Command nvidia-smi.exe -ErrorAction Stop).Source
$targetNormalized = Normalize-GpuUuid $GpuUuid
$gpuRows = & $nvidiaSmi '--query-gpu=uuid,name' '--format=csv,noheader,nounits' 2>$null
if ($LASTEXITCODE -ne 0) { throw 'nvidia-smi GPU identity query failed' }
$identityMatches = @($gpuRows | Where-Object {
    $candidate = ($_ -split ',', 2)[0]
    try { (Normalize-GpuUuid $candidate) -eq $targetNormalized } catch { $false }
})
if ($identityMatches.Count -ne 1) {
    throw "Expected exactly one physical GPU for UUID $GpuUuid"
}
if ((Get-TargetComputeProcesses $nvidiaSmi $GpuUuid).Count -ne 0) {
    throw "Target GPU $GpuUuid already has a compute process; active canaries are never co-scheduled"
}

[void](New-Item -ItemType Directory -Path $OutputRoot)
$controllerStartedUtc = (Get-Date).ToUniversalTime()
$originalVisible = [Environment]::GetEnvironmentVariable('CUDA_VISIBLE_DEVICES', 'Process')
$candidateReceipts = @()
try {
    [Environment]::SetEnvironmentVariable('CUDA_VISIBLE_DEVICES', $GpuUuid, 'Process')
    for ($candidateIndex = 0; $candidateIndex -lt $Hazards.Count; ++$candidateIndex) {
        if ((Get-FileSha256 $PSCommandPath) -ne $controllerSha) {
            throw 'Controller bytes changed during the sweep'
        }
        $hazardCount = [int]$Hazards[$candidateIndex]
        $candidateName = ('candidate-{0:D2}-hazards-{1}' -f ($candidateIndex + 1), $hazardCount)
        $candidateRoot = Join-Path $OutputRoot $candidateName
        [void](New-Item -ItemType Directory -Path $candidateRoot)
        if ((Get-TargetComputeProcesses $nvidiaSmi $GpuUuid).Count -ne 0) {
            throw "Target GPU became busy before $candidateName"
        }

        $stdoutPath = Join-Path $candidateRoot 'stdout.txt'
        $stderrPath = Join-Path $candidateRoot 'stderr.txt'
        $jsonPath = Join-Path $candidateRoot 'benchmark.json'
        $telemetryPath = Join-Path $candidateRoot 'telemetry.csv'
        $computeProcessPath = Join-Path $candidateRoot 'compute-processes.csv'
        $arguments = @(
            '--mode', 'gpu-crt',
            '--device', '0',
            '--shift', [string]$Shift,
            '--crt-pattern', 'fixed',
            '--crt-file', $CrtFile,
            '--fermat-core', $FermatCore,
            '--fermat-window-bits', [string]$FermatWindowBits,
            '--cgbn-tpi', [string]$CgbnTpi,
            '--sieve-core', $SieveCore,
            '--sieve-primes', [string]$SievePrimes,
            '--hazards', [string]$hazardCount,
            '--crt-tail-round', [string]$CrtTailRound,
            '--residue-core', 'reciprocal',
            '--window-size', '0',
            '--target-merit', $TargetMerit.ToString([Globalization.CultureInfo]::InvariantCulture),
            '--select-percent', '100',
            '--selection-policy', 'ranked',
            '--hash-hex', $HashHex,
            '--warmup', [string]$WarmupSeconds,
            '--seconds', [string]$MeasureSeconds,
            '--repeats', '1',
            '--verify', [string]$VerifySamples,
            '--json', $jsonPath
        )
        $telemetryArguments = @(
            '--query-gpu=timestamp,uuid,utilization.gpu,utilization.memory,power.draw.average,power.limit,clocks.current.graphics,clocks.current.memory,temperature.gpu,memory.used',
            '--format=csv,noheader,nounits',
            '-lms', '1000',
            '-i', $GpuUuid
        )
        $computeSamplerArguments = @(
            '--query-compute-apps=gpu_uuid,pid,process_name',
            '--format=csv,noheader,nounits',
            '-lms', '1000'
        )
        $sampler = $null
        $computeSampler = $null
        $process = $null
        $timedOut = $false
        $telemetrySamplerWasRunning = $false
        $computeSamplerWasRunning = $false
        $candidateStartUtc = (Get-Date).ToUniversalTime()
        $processLifetime = [Diagnostics.Stopwatch]::StartNew()
        try {
            $sampler = Start-Process -FilePath $nvidiaSmi `
                -ArgumentList (Join-Arguments $telemetryArguments) `
                -RedirectStandardOutput $telemetryPath `
                -RedirectStandardError (Join-Path $candidateRoot 'telemetry-stderr.txt') `
                -WindowStyle Hidden -PassThru
            $computeSampler = Start-Process -FilePath $nvidiaSmi `
                -ArgumentList (Join-Arguments $computeSamplerArguments) `
                -RedirectStandardOutput $computeProcessPath `
                -RedirectStandardError (Join-Path $candidateRoot 'compute-processes-stderr.txt') `
                -WindowStyle Hidden -PassThru
            $process = Start-Process -FilePath $BenchExe `
                -ArgumentList (Join-Arguments $arguments) `
                -RedirectStandardOutput $stdoutPath `
                -RedirectStandardError $stderrPath `
                -WindowStyle Hidden -PassThru
            $remainingMs = [math]::Max(
                1,
                [int](1000.0 * $ChildTimeoutSeconds - $processLifetime.Elapsed.TotalMilliseconds))
            if (-not $process.WaitForExit($remainingMs)) {
                $timedOut = $true
                $process.Kill()
                $process.WaitForExit()
            }
        }
        finally {
            $processLifetime.Stop()
            $candidateEndUtc = (Get-Date).ToUniversalTime()
            $telemetrySamplerWasRunning = $sampler -and -not $sampler.HasExited
            $computeSamplerWasRunning = $computeSampler -and -not $computeSampler.HasExited
            if ($sampler -and -not $sampler.HasExited) {
                $sampler.Kill()
                $sampler.WaitForExit()
            }
            if ($computeSampler -and -not $computeSampler.HasExited) {
                $computeSampler.Kill()
                $computeSampler.WaitForExit()
            }
        }
        if ($timedOut) { throw "$candidateName exceeded the hard child timeout" }
        if ($process.ExitCode -ne 0) {
            throw "$candidateName failed with exit code $($process.ExitCode)"
        }
        if (-not $telemetrySamplerWasRunning -or -not $computeSamplerWasRunning) {
            throw "$candidateName lost a physical sampler before the benchmark ended"
        }
        $processWallSeconds = ($candidateEndUtc - $candidateStartUtc).TotalSeconds
        $minimumComputeSightings = [math]::Max(10, [math]::Floor($processWallSeconds - 5.0))
        $computeSightings = Assert-ComputeProcessLog `
            $computeProcessPath $GpuUuid $process.Id $minimumComputeSightings
        if ((Get-TargetComputeProcesses $nvidiaSmi $GpuUuid).Count -ne 0) {
            throw "Target GPU still has a compute process after $candidateName"
        }
        if (-not (Test-Path -LiteralPath $jsonPath -PathType Leaf)) {
            throw "$candidateName produced no benchmark JSON"
        }

        $result = Get-Content -Raw -LiteralPath $jsonPath | ConvertFrom-Json
        if (-not $result.correctness.passed -or [int64]$result.correctness.mismatches -ne 0) {
            throw "$candidateName failed exact verification"
        }
        if ([int]$result.device.cuda_index -ne 0 -or
            (Normalize-GpuUuid ([string]$result.device.uuid)) -ne $targetNormalized) {
            throw "$candidateName executed on the wrong physical GPU"
        }
        if ([int]$result.work.shift -ne $Shift -or
            [int]$result.work.hazards_per_batch -ne $hazardCount) {
            throw "$candidateName result identity mismatch"
        }
        $actualMeasureSeconds = [double]$result.native_counters.elapsed_seconds
        $maximumBatchSeconds = [double]$result.pipeline_boundary_timing.maximum_batch_wall_seconds
        if ($actualMeasureSeconds -lt $MeasureSeconds -or
            $maximumBatchSeconds -gt 0.75 -or
            $actualMeasureSeconds -gt ($MeasureSeconds + $maximumBatchSeconds + 0.05)) {
            throw "$candidateName violated the measurement overshoot/latency boundary"
        }
        $autotune = $result.autotune
        if ($autotune.sieve_core_autotuned -or
            $autotune.cgbn_tpi_autotuned -or
            $autotune.fermat_variant_autotuned -or
            $autotune.sieve_depth_autotuned -or
            $autotune.hazard_batch_autotuned -or
            $autotune.crt_tail_round_autotuned) {
            throw "$candidateName unexpectedly enabled an internal micro-autotuner"
        }

        $samples = @(Read-Telemetry $telemetryPath $candidateStartUtc $candidateEndUtc $GpuUuid)
        if ($samples.Count -lt 20) {
            throw "$candidateName has fewer than 20 physical telemetry samples"
        }
        $powerIntegral = Integrate-Power $samples
        $startGapSeconds = ($samples[0].utc - $candidateStartUtc).TotalSeconds
        $endGapSeconds = ($candidateEndUtc - $samples[-1].utc).TotalSeconds
        if ($startGapSeconds -gt 2.0 -or $endGapSeconds -gt 2.0 -or
            $powerIntegral.covered_seconds -lt ($processWallSeconds - 4.0)) {
            throw "$candidateName telemetry does not cover the process wall"
        }
        $completedHazards = [int64]$result.native_counters.completed_hazards
        if ($completedHazards -le 0) { throw "$candidateName completed zero hazards" }
        $receipt = [ordered]@{
            schema = 'horizon-d10-gpu-crt-physical-candidate-v1'
            claim_boundary = 'hypothesis_only_not_production_promotion'
            candidate = $candidateName
            gpu_uuid = $GpuUuid
            controller_sha256 = $controllerSha
            nvidia_smi_sha256 = Get-FileSha256 $nvidiaSmi
            bench_sha256 = $benchSha
            crt_sha256 = $crtSha
            shift = $Shift
            hazards_per_batch = $hazardCount
            process_wall_seconds = $processWallSeconds
            actual_measure_elapsed_seconds = $actualMeasureSeconds
            maximum_batch_wall_seconds = $maximumBatchSeconds
            child_timeout_seconds = $ChildTimeoutSeconds
            warmup_seconds = $WarmupSeconds
            measure_seconds = $MeasureSeconds
            telemetry_samples = $samples.Count
            mean_gpu_util_percent = Mean-Value $samples 'gpu_util_percent'
            mean_memory_util_percent = Mean-Value $samples 'memory_util_percent'
            mean_power_w = Mean-Value $samples 'power_w'
            energy_coverage_seconds = $powerIntegral.covered_seconds
            energy_joules_raw = $powerIntegral.joules
            startup_amortized_joules_per_measured_hazard_diagnostic = $powerIntegral.joules / $completedHazards
            peak_memory_mib = Max-Value $samples 'memory_used_mib'
            peak_temperature_c = Max-Value $samples 'temperature_c'
            mean_graphics_clock_mhz = Mean-Value $samples 'graphics_clock_mhz'
            mean_real_fermat_tests_per_second = [double]$result.summary.mean_real_fermat_tests_per_second
            mean_real_probable_prime_pps = [double]$result.summary.mean_real_probable_prime_pps
            mean_hazards_per_second = [double]$result.summary.mean_hazards_per_second
            completed_hazards = $completedHazards
            completed_fermat_tests = [int64]$result.native_counters.completed_fermat_tests
            correctness_passed = $true
            mismatches = 0
            benchmark_json_sha256 = Get-FileSha256 $jsonPath
            stdout_sha256 = Get-FileSha256 $stdoutPath
            stderr_sha256 = Get-FileSha256 $stderrPath
            telemetry_sha256 = Get-FileSha256 $telemetryPath
            compute_process_log_sha256 = Get-FileSha256 $computeProcessPath
            benchmark_compute_process_sightings = $computeSightings
            minimum_compute_process_sightings = $minimumComputeSightings
            telemetry_sampler_stayed_live = $telemetrySamplerWasRunning
            compute_sampler_stayed_live = $computeSamplerWasRunning
            telemetry_stderr_sha256 = Get-FileSha256 (Join-Path $candidateRoot 'telemetry-stderr.txt')
            compute_process_stderr_sha256 = Get-FileSha256 (Join-Path $candidateRoot 'compute-processes-stderr.txt')
            production_finite_ledger_required = $true
        }
        $receiptPath = Join-Path $candidateRoot 'candidate-receipt.json'
        Write-ExclusiveUtf8 $receiptPath (($receipt | ConvertTo-Json -Depth 8) + "`n")
        $candidateReceipts += $receipt
    }
}
finally {
    [Environment]::SetEnvironmentVariable('CUDA_VISIBLE_DEVICES', $originalVisible, 'Process')
}

$pareto = @()
foreach ($candidate in $candidateReceipts) {
    $dominated = $false
    foreach ($other in $candidateReceipts) {
        if ($other.candidate -eq $candidate.candidate) { continue }
        $notWorse =
            $other.mean_hazards_per_second -ge $candidate.mean_hazards_per_second -and
            $other.peak_memory_mib -le $candidate.peak_memory_mib
        $strictlyBetter =
            $other.mean_hazards_per_second -gt $candidate.mean_hazards_per_second -or
            $other.peak_memory_mib -lt $candidate.peak_memory_mib
        if ($notWorse -and $strictlyBetter) {
            $dominated = $true
            break
        }
    }
    if (-not $dominated) { $pareto += $candidate.candidate }
}

$summary = [ordered]@{
    schema = 'horizon-d10-gpu-crt-physical-sweep-v1'
    claim_boundary = 'hypothesis_only_not_production_promotion'
    started_utc = $controllerStartedUtc.ToString('o')
    finished_utc = (Get-Date).ToUniversalTime().ToString('o')
    gpu_uuid = $GpuUuid
    controller_sha256 = $controllerSha
    nvidia_smi_sha256 = Get-FileSha256 $nvidiaSmi
    bench_sha256 = $benchSha
    crt_sha256 = $crtSha
    shift = $Shift
    candidate_count = $candidateReceipts.Count
    candidates = $candidateReceipts
    provisional_throughput_memory_frontier = $pareto
    energy_pareto_ready = $false
    pareto_frontier = @()
    winner = $null
    promotion = $false
    next_gate = 'ABBA confirmation then finite production ledger canary'
}
if ((Get-FileSha256 $PSCommandPath) -ne $controllerSha) {
    throw 'Controller bytes changed before the terminal receipt'
}
Write-ExclusiveUtf8 (Join-Path $OutputRoot 'sweep-receipt.json') (($summary | ConvertTo-Json -Depth 10) + "`n")
Write-Output (Join-Path $OutputRoot 'sweep-receipt.json')
