$ErrorActionPreference = 'Stop'
$stage = 'C:\Gapcoin\stage\RIECOIN-CUDA-VERTICAL-20260825-v1'
$exe = Join-Path $stage 'riecoin-cuda-sieve-prototype.exe'
$expectedUuid = 'GPU-9b4a9af7-c0e9-a061-212b-9d31188a24ac'
$gpu = & nvidia-smi --query-gpu=index,uuid --format=csv,noheader |
    ForEach-Object {
        $fields = $_ -split ','
        [pscustomobject]@{ Index = [int]$fields[0].Trim(); Uuid = $fields[1].Trim() }
    } | Where-Object Uuid -eq $expectedUuid
if ($null -eq $gpu) { throw 'AUTHORIZED_GPU_UUID_NOT_FOUND' }
$stdout = Join-Path $stage 'run-stdout.txt'
$stderr = Join-Path $stage 'run-stderr.txt'
$watch = [System.Diagnostics.Stopwatch]::StartNew()
$argumentLine = "--device $($gpu.Index) --expect-uuid $expectedUuid --candidates 1048576 --prime-limit 32768 --pattern 0 --target-bits 1152 --initial-target-bits 888 --factor-max 536870912 --primorial-offset 114023297140211"
$startInfo = [System.Diagnostics.ProcessStartInfo]::new()
$startInfo.FileName = $exe
$startInfo.Arguments = $argumentLine
$startInfo.WorkingDirectory = $stage
$startInfo.UseShellExecute = $false
$startInfo.CreateNoWindow = $true
$startInfo.RedirectStandardOutput = $true
$startInfo.RedirectStandardError = $true
$process = [System.Diagnostics.Process]::new()
$process.StartInfo = $startInfo
if (-not $process.Start()) { throw 'CANARY_PROCESS_START_FAILED' }
if (-not $process.WaitForExit(5000)) {
    Stop-Process -Id $process.Id -Force
    $process.WaitForExit()
    $timeoutStdout = $process.StandardOutput.ReadToEnd()
    $timeoutStderr = $process.StandardError.ReadToEnd()
    [System.IO.File]::WriteAllText($stdout, $timeoutStdout)
    [System.IO.File]::WriteAllText($stderr, $timeoutStderr)
    if ($timeoutStdout.Length -ne 0) { Write-Output $timeoutStdout }
    if ($timeoutStderr.Length -ne 0) { Write-Error $timeoutStderr }
    throw 'BOUNDED_CANARY_TIMEOUT'
}
$watch.Stop()
$capturedStdout = $process.StandardOutput.ReadToEnd()
$capturedStderr = $process.StandardError.ReadToEnd()
[System.IO.File]::WriteAllText($stdout, $capturedStdout)
[System.IO.File]::WriteAllText($stderr, $capturedStderr)
if ($process.ExitCode -ne 0) {
    Get-Content -LiteralPath $stderr -Tail 80
    throw "CANARY_EXIT_$($process.ExitCode)"
}
Write-Output "authorized_uuid=$expectedUuid device_index=$($gpu.Index) wall_ms=$($watch.Elapsed.TotalMilliseconds)"
Get-Content -LiteralPath $stdout
if ((Get-Item -LiteralPath $stderr).Length -ne 0) {
    Get-Content -LiteralPath $stderr -Tail 80
    throw 'NONEMPTY_STDERR'
}
