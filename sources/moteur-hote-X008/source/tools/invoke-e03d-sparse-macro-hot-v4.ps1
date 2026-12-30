[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [ValidateSet('OFF', 'ON')]
    [string]$Mode,
    [ValidateRange(4, 10000)]
    [int]$Repeats = 1536,
    [ValidateRange(14, 50000000)]
    [int]$SievePrimes = 1000000,
    [ValidateRange(0, 4)]
    [int]$OracleRepeats = 4,
    [string]$Stage = 'C:\Gapcoin\run\e03d-sparse-macro-8a5825b1'
)

$ErrorActionPreference = 'Stop'
if (($Repeats % 4) -ne 0) {
    throw 'Repeats must be a multiple of four'
}
$exe = Join-Path $Stage 'gpu-crt-sparse-macro-hot-v4.exe'
$dll = Join-Path $Stage 'gapminer-cuda.dll'
$trace = Join-Path $Stage (
    "trace-hot-v4-$Mode-r$Repeats-c92-p$SievePrimes-o$OracleRepeats.txt")
$expectedExe = 'D0E8693B8BFFD30FBC7D7AC5BFE8339295CA4B5CF5B4ADE8BBA126565054BA77'
$expectedDll = '8A5825B1CE533D1E7354D6696151F5A16EEC58C18487D881C4E4E16A839AABE1'
if ((Get-FileHash -LiteralPath $exe -Algorithm SHA256).Hash -ne $expectedExe -or
    (Get-FileHash -LiteralPath $dll -Algorithm SHA256).Hash -ne $expectedDll) {
    throw 'sealed sparse macro hot input hash mismatch'
}
if (Test-Path -LiteralPath $trace) {
    throw "create-only trace exists: $trace"
}

$minerBefore = @(13516, 11024 | ForEach-Object {
    $item = Get-Process -Id $_ -ErrorAction Stop
    [pscustomobject]@{
        pid = $item.Id
        start_utc = $item.StartTime.ToUniversalTime().ToString('o')
    }
})

$startInfo = [Diagnostics.ProcessStartInfo]::new()
$startInfo.FileName = $exe
$startInfo.Arguments = '"' + $dll + '" --perf-repeats ' + $Repeats +
    ' --perf-rows 32 --perf-origin-stride 32' +
    ' --macro-warmup-repeats 4 --macro-oracle-repeats ' + $OracleRepeats +
    ' --macro-origin-cycle-repeats 92 --macro-only 1'
$startInfo.WorkingDirectory = $Stage
$startInfo.UseShellExecute = $false
$startInfo.CreateNoWindow = $true
$startInfo.RedirectStandardOutput = $true
$startInfo.RedirectStandardError = $true
$startInfo.EnvironmentVariables['CUDA_VISIBLE_DEVICES'] =
    'GPU-9b4a9af7-c0e9-a061-212b-9d31188a24ac'
$startInfo.EnvironmentVariables['GAPMINER_CRT_SPARSE_RANK_QUEUE'] = '1'
$startInfo.EnvironmentVariables['GAPMINER_CRT_SPARSE_MACRO_SIEVE_CACHE'] =
    if ($Mode -eq 'ON') { '1' } else { '0' }
$startInfo.EnvironmentVariables['GAPMINER_CRT_SIEVE_PRIMES'] =
    [string]$SievePrimes
$startInfo.EnvironmentVariables['GAPMINER_GPU_CRT_STABLE_TIP_EPOCH'] = '1'
$startInfo.EnvironmentVariables['GAPMINER_CRT_CAUSAL_TRACE'] = '1'
$startInfo.EnvironmentVariables['GAPMINER_CRT_CAUSAL_TRACE_FILE'] = $trace
foreach ($name in @(
    'GAPMINER_CRT_BITMAP_ROW_FRONTIER',
    'GAPMINER_CRT_BITMAP_ACTIVE_TAIL_BREAK',
    'GAPMINER_CRT_SPARSE_SHARED_WINDOW',
    'GAPMINER_CRT_SPARSE_SEPARATE_REDUCTION',
    'GAPMINER_CRT_SPARSE_BINARY_EXPONENT')) {
    [void]$startInfo.EnvironmentVariables.Remove($name)
}

$process = [Diagnostics.Process]::new()
$process.StartInfo = $startInfo
$stopwatch = [Diagnostics.Stopwatch]::StartNew()
if (-not $process.Start()) {
    throw 'cannot start sparse macro hot replay'
}
$stdoutTask = $process.StandardOutput.ReadToEndAsync()
$stderrTask = $process.StandardError.ReadToEndAsync()
$completed = $process.WaitForExit(60000)
if (-not $completed) {
    try { $process.Kill() } catch {}
    $process.WaitForExit()
}
$stopwatch.Stop()

$actions = @()
if (Test-Path -LiteralPath $trace) {
    foreach ($line in [IO.File]::ReadAllLines($trace)) {
        $match = [regex]::Match(
            $line,
            'round=([^ ]+).*sparse_macro_action=([^ ]+) sparse_macro_slice=([^ ]+) sparse_macro_productions=([^ ]+) sparse_macro_serves=([^ ]+) sparse_macro_legacy_batches=([^ ]+)')
        if ($match.Success) {
            $actions += [pscustomobject]@{
                round = $match.Groups[1].Value
                action = [int]$match.Groups[2].Value
                slice = [int]$match.Groups[3].Value
                productions = [uint64]$match.Groups[4].Value
                serves = [uint64]$match.Groups[5].Value
                legacy = [uint64]$match.Groups[6].Value
            }
        }
    }
}

$minerAfter = @(13516, 11024 | ForEach-Object {
    $item = Get-Process -Id $_ -ErrorAction Stop
    [pscustomobject]@{
        pid = $item.Id
        start_utc = $item.StartTime.ToUniversalTime().ToString('o')
    }
})
$minersStable =
    (($minerBefore | ConvertTo-Json -Compress) -eq
     ($minerAfter | ConvertTo-Json -Compress))

$actionPass = $actions.Count -eq 5
if ($actionPass -and $Mode -eq 'OFF') {
    $actionPass = (@($actions | Where-Object { $_.action -ne 0 }).Count -eq 0) -and
        ($actions[-1].legacy -eq [uint64](4 + $Repeats + 1))
}
if ($actionPass -and $Mode -eq 'ON') {
    $actionPass =
        $actions[0].action -eq 1 -and $actions[0].slice -eq 0 -and
        $actions[1].action -eq 2 -and $actions[1].slice -eq 1 -and
        $actions[2].action -eq 2 -and $actions[2].slice -eq 2 -and
        $actions[3].action -eq 2 -and $actions[3].slice -eq 3 -and
        $actions[4].action -eq 1 -and $actions[4].slice -eq 0 -and
        $actions[-1].productions -eq [uint64]((4 + $Repeats) / 4 + 1) -and
        $actions[-1].serves -eq [uint64](3 * (4 + $Repeats) / 4) -and
        $actions[-1].legacy -eq 0
}

$result = [pscustomobject]@{
    schema = 'e03d-sparse-macro-hot-arm-v4'
    mode = $Mode
    repeats = $Repeats
    sieve_primes = $SievePrimes
    oracle_repeats = $OracleRepeats
    wall_seconds = [math]::Round($stopwatch.Elapsed.TotalSeconds, 6)
    timed_out = -not $completed
    exit_code = if ($completed) { $process.ExitCode } else { -1 }
    action_pass = $actionPass
    miners_stable = $minersStable
    stdout = [string]$stdoutTask.Result.Trim()
    stderr = [string]$stderrTask.Result.Trim()
    trace_sha256 = if (Test-Path -LiteralPath $trace) {
        (Get-FileHash -LiteralPath $trace -Algorithm SHA256).Hash
    } else { '' }
    actions = $actions
    miner_pids = $minerAfter
}
$result | ConvertTo-Json -Compress -Depth 5
if (-not $completed -or $process.ExitCode -ne 0 -or
    -not $actionPass -or -not $minersStable) {
    exit 1
}
