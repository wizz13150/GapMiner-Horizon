[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [ValidateSet('Control', 'ActiveTail')]
    [string]$Mode,
    [Parameter(Mandatory = $true)]
    [ValidatePattern('^GPU-[0-9a-fA-F-]{36}$')]
    [string]$GpuUuid,
    [ValidateRange(0, 10000)]
    [int]$PerfRepeats = 0,
    [ValidateRange(1, 4096)]
    [int]$PerfRows = 512,
    [ValidateRange(1, 60)]
    [int]$TimeoutSeconds = 60,
    [string]$StageRoot = 'C:\Gapcoin\run\horizon-e03d-active-tail-d4d7adf1'
)

$ErrorActionPreference = 'Stop'
$replay = Join-Path $StageRoot 'gpu-crt-canonical-cuda-replay.exe'
$plugin = Join-Path $StageRoot 'gapminer-cuda.dll'
$expectedReplay = '4064bd4e20349ad3750c27f7c88a6336d9f491f2eff3a658ba6bbd1bb025d4b2'
$expectedPlugin = 'd4d7adf103bc2bb37df62c2c216a5147079513725326f4d6e68d333ad951296e'

foreach ($pair in @(
    [pscustomobject]@{ Path = $replay; Hash = $expectedReplay },
    [pscustomobject]@{ Path = $plugin; Hash = $expectedPlugin }
)) {
    if (-not (Test-Path -LiteralPath $pair.Path -PathType Leaf)) {
        throw "missing replay input: $($pair.Path)"
    }
    $actual = (Get-FileHash -LiteralPath $pair.Path -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($actual -ne $pair.Hash) {
        throw "replay input hash mismatch: $($pair.Path)"
    }
}

$arguments = '"' + $plugin + '"'
if ($PerfRepeats -ne 0) {
    $arguments += " --perf-repeats $PerfRepeats --perf-rows $PerfRows"
}

$startInfo = New-Object System.Diagnostics.ProcessStartInfo
$startInfo.FileName = $replay
$startInfo.Arguments = $arguments
$startInfo.WorkingDirectory = $StageRoot
$startInfo.UseShellExecute = $false
$startInfo.CreateNoWindow = $true
$startInfo.RedirectStandardOutput = $true
$startInfo.RedirectStandardError = $true
$startInfo.EnvironmentVariables['CUDA_VISIBLE_DEVICES'] = $GpuUuid
$startInfo.EnvironmentVariables['GAPMINER_CRT_BITMAP_ROW_FRONTIER'] = '1'
$startInfo.EnvironmentVariables['GAPMINER_CRT_BITMAP_EPOCH_WAVES'] = '4'
$startInfo.EnvironmentVariables['GAPMINER_GPU_CRT_STABLE_TIP_EPOCH'] = '1'
$startInfo.EnvironmentVariables['GAPMINER_CRT_BITMAP_ACTIVE_TAIL_BREAK'] =
    if ($Mode -eq 'ActiveTail') { '1' } else { '0' }

$process = New-Object System.Diagnostics.Process
$process.StartInfo = $startInfo
$startedUtc = [DateTime]::UtcNow
$stopwatch = [Diagnostics.Stopwatch]::StartNew()
if (-not $process.Start()) {
    throw 'failed to start canonical replay'
}
$stdoutTask = $process.StandardOutput.ReadToEndAsync()
$stderrTask = $process.StandardError.ReadToEndAsync()
$completed = $process.WaitForExit($TimeoutSeconds * 1000)
if (-not $completed) {
    try { $process.Kill() } catch {}
    $process.WaitForExit()
}
$stopwatch.Stop()
$stdout = $stdoutTask.Result.Trim()
$stderr = $stderrTask.Result.Trim()
$exitCode = if ($completed) { $process.ExitCode } else { -1 }

[pscustomobject]@{
    schema = 'horizon-e03d-canonical-replay-arm-v1'
    mode = $Mode
    gpu_uuid = $GpuUuid
    started_utc = $startedUtc.ToString('o')
    wall_seconds = [math]::Round($stopwatch.Elapsed.TotalSeconds, 6)
    timeout_seconds = $TimeoutSeconds
    timed_out = -not $completed
    exit_code = $exitCode
    perf_repeats = $PerfRepeats
    perf_rows = if ($PerfRepeats -ne 0) { $PerfRows } else { 0 }
    plugin_sha256 = $expectedPlugin
    replay_sha256 = $expectedReplay
    stdout = $stdout
    stderr = $stderr
} | ConvertTo-Json -Compress

if (-not $completed -or $exitCode -ne 0) {
    exit 1
}
