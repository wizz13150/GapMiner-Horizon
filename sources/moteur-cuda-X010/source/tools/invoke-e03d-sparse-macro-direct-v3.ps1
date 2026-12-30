[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [ValidateSet('OFF', 'ON')]
    [string]$Mode,
    [string]$Stage = 'C:\Gapcoin\run\e03d-sparse-macro-394285de'
)

$ErrorActionPreference = 'Stop'
$exe = Join-Path $Stage 'gpu-crt-sparse-macro-replay-v3.exe'
$dll = Join-Path $Stage 'gapminer-cuda.dll'
$trace = Join-Path $Stage ("trace-v3-$Mode.txt")
$expectedExe = '0D174023691F1ADB84ED39C4C58010994BF0E4DEB798AB41B3960E175B4C79FF'
$expectedDll = '394285DEC6338A263B32BB017AF1CAEC69F066C254E70CEEB3DC88A21BFF43BD'
if ((Get-FileHash -LiteralPath $exe -Algorithm SHA256).Hash -ne $expectedExe -or
    (Get-FileHash -LiteralPath $dll -Algorithm SHA256).Hash -ne $expectedDll) {
    throw 'sealed sparse macro input hash mismatch'
}
if (Test-Path -LiteralPath $trace) {
    throw "create-only trace exists: $trace"
}

$startInfo = [Diagnostics.ProcessStartInfo]::new()
$startInfo.FileName = $exe
$startInfo.Arguments = '"' + $dll +
    '" --perf-repeats 4 --perf-rows 32 --perf-origin-stride 32 --macro-only 1'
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
$startInfo.EnvironmentVariables['GAPMINER_CRT_SIEVE_PRIMES'] = '1000000'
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
    throw 'cannot start sparse macro replay'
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
            'round=([^ ]+).*sparse_macro_action=([^ ]+) sparse_macro_slice=([^ ]+) sparse_macro_productions=([^ ]+) sparse_macro_serves=([^ ]+) sparse_macro_legacy_batches=([^ ]+) tests=([^ ]+) positives=([^ ]+).*sieve_gpu_s=([^ ]+) prp_gpu_s=([^ ]+).*total_wall_s=([^ ]+)')
        if ($match.Success) {
            $actions += [pscustomobject]@{
                round = $match.Groups[1].Value
                action = $match.Groups[2].Value
                slice = $match.Groups[3].Value
                productions = $match.Groups[4].Value
                serves = $match.Groups[5].Value
                legacy = $match.Groups[6].Value
                tests = $match.Groups[7].Value
                positives = $match.Groups[8].Value
                sieve_s = $match.Groups[9].Value
                prp_s = $match.Groups[10].Value
                wall_s = $match.Groups[11].Value
            }
        }
    }
}

$result = [pscustomobject]@{
    schema = 'e03d-sparse-macro-direct-arm-v3'
    mode = $Mode
    wall_seconds = [math]::Round($stopwatch.Elapsed.TotalSeconds, 6)
    timed_out = -not $completed
    exit_code = if ($completed) { $process.ExitCode } else { -1 }
    stdout = [string]$stdoutTask.Result.Trim()
    stderr = [string]$stderrTask.Result.Trim()
    trace_sha256 = if (Test-Path -LiteralPath $trace) {
        (Get-FileHash -LiteralPath $trace -Algorithm SHA256).Hash
    } else { '' }
    actions = $actions
    miner_pids = @(13516, 11024 | ForEach-Object {
        $item = Get-Process -Id $_ -ErrorAction Stop
        [pscustomobject]@{
            pid = $item.Id
            start_utc = $item.StartTime.ToUniversalTime().ToString('o')
        }
    })
}
$result | ConvertTo-Json -Compress -Depth 5
if (-not $completed -or $process.ExitCode -ne 0) {
    exit 1
}
