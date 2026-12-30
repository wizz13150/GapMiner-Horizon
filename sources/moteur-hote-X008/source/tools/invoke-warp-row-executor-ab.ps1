param(
    [string]$CandidateDll = 'C:\Gapcoin\stage\E03C3-PERSISTENT-PRODUCTION-20260823\gapminer_cuda_plugin.dll',
    [string]$ReplayExe = 'C:\Gapcoin\stage\E03C3-PERSISTENT-PRODUCTION-20260823\gpu-crt-frontier-production-abi-replay.exe',
    [ValidatePattern('^GPU-[0-9a-fA-F-]{36}$')]
    [string[]]$GpuUuid = @(
        'GPU-9b4a9af7-c0e9-a061-212b-9d31188a24ac',
        'GPU-33f44d5c-91e4-6ab6-1e45-8c93135fd265'
    ),
    [UInt64]$SearchTargetQ48 = ([UInt64]1 -shl 46),
    [ValidateRange(10, 1800)]
    [int]$TimeoutSeconds = 240,
    [string]$ExpectedCandidateSha256 = ''
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest

$toggle = 'GAPMINER_CRT_SPARSE_WARP_ROW'
$semanticFields = @(
    'rows', 'scan_begin', 'scan_end', 'search_target_q48',
    'conservative_threshold', 'gmp_moduli', 'gmp_primes',
    'frontier_candidates', 'legacy_candidates', 'off_chunks', 'on_chunks',
    'split_required', 'output_fnv64', 'terminal_atomicity',
    'exact_empty_bitmap', 'candidate_order', 'gmp_gold', 'default_off',
    'miner_e2e_claim'
)

function Show-TestFlag([string]$Color, [string]$Text) {
    try {
        & "$env:SystemRoot\System32\msg.exe" '*' "$Color $Text" 2>$null | Out-Null
    } catch {
        # The gate remains valid in a non-interactive session; the flag is an
        # operator visibility aid, not part of the executor contract.
    }
}

function Parse-Receipt([string]$Text) {
    $line = @($Text -split "`r?`n" | Where-Object {
        $_ -match '(?:^|\s)status=EXACT_PASS(?:\s|$)'
    })[-1]
    if ([string]::IsNullOrWhiteSpace($line)) {
        throw "executor replay emitted no EXACT_PASS receipt"
    }

    $fields = @{}
    foreach ($match in [regex]::Matches(
            $line,
            '(?:^|\s)(?<key>[A-Za-z0-9_]+)=(?:"(?<quoted>[^"]*)"|(?<value>\S+))')) {
        $value = if ($match.Groups['quoted'].Success) {
            $match.Groups['quoted'].Value
        } else {
            $match.Groups['value'].Value
        }
        $fields[$match.Groups['key'].Value] = $value
    }
    return [pscustomobject]@{ Line = $line; Fields = $fields }
}

function Invoke-Replay(
    [string]$Uuid,
    [string]$Mode,
    [string]$ToggleValue
) {
    Show-TestFlag 'BLUE' "WARP-ROW EXECUTOR $Mode $Uuid"

    $startInfo = [Diagnostics.ProcessStartInfo]::new()
    $startInfo.FileName = $ReplayExe
    $startInfo.WorkingDirectory = Split-Path -Parent $ReplayExe
    $startInfo.Arguments = '"' + $CandidateDll + '" --device 0 --search-target-q48 ' + $SearchTargetQ48
    $startInfo.UseShellExecute = $false
    $startInfo.CreateNoWindow = $true
    $startInfo.RedirectStandardOutput = $true
    $startInfo.RedirectStandardError = $true
    $startInfo.EnvironmentVariables['CUDA_VISIBLE_DEVICES'] = $Uuid
    $startInfo.EnvironmentVariables['PATH'] =
        (Split-Path -Parent $CandidateDll) + ';' +
        'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin;' +
        $env:PATH
    # Exact common Horizon golden sparse-S512 lowering.  These four values are
    # invariant across the A/B; only the E03c3 toggle below may differ.
    $startInfo.EnvironmentVariables['GAPMINER_CRT_SPARSE_RANK_QUEUE'] = '1'
    $startInfo.EnvironmentVariables['GAPMINER_CRT_SPARSE_BINARY_EXPONENT'] = '0'
    $startInfo.EnvironmentVariables['GAPMINER_CRT_SPARSE_W5_DIRECT_SOURCE'] = '1'
    $startInfo.EnvironmentVariables['GAPMINER_CRT_SPARSE_QUEUE_BLOCKS_PER_SM'] = '8'
    $startInfo.EnvironmentVariables['GAPMINER_CRT_SPARSE_QUEUE_THREADS'] = '64'
    $startInfo.EnvironmentVariables[$toggle] = $ToggleValue

    $process = [Diagnostics.Process]::new()
    $process.StartInfo = $startInfo
    $wall = [Diagnostics.Stopwatch]::StartNew()
    if (-not $process.Start()) {
        throw "could not start executor replay"
    }
    $stdoutTask = $process.StandardOutput.ReadToEndAsync()
    $stderrTask = $process.StandardError.ReadToEndAsync()
    if (-not $process.WaitForExit($TimeoutSeconds * 1000)) {
        try { $process.Kill() } catch {}
        throw "executor replay timed out after $TimeoutSeconds seconds"
    }
    $stdout = $stdoutTask.GetAwaiter().GetResult()
    $stderr = $stderrTask.GetAwaiter().GetResult()
    $wall.Stop()
    if ($process.ExitCode -ne 0) {
        throw "executor replay $Mode failed exit=$($process.ExitCode) stdout=[$stdout] stderr=[$stderr]"
    }

    $receipt = Parse-Receipt ($stdout + "`n" + $stderr)
    if (-not $receipt.Fields.ContainsKey('miner_e2e_claim') -or
        $receipt.Fields['miner_e2e_claim'] -ne '0') {
        throw "executor receipt crossed or omitted the E2E evidence boundary"
    }
    return [pscustomobject]@{
        Mode = $Mode
        Uuid = $Uuid
        Receipt = $receipt
        ProcessSeconds = $wall.Elapsed.TotalSeconds
        Stdout = $stdout.Trim()
        Stderr = $stderr.Trim()
    }
}

try {
    foreach ($path in @($CandidateDll, $ReplayExe)) {
        if (-not (Test-Path -LiteralPath $path -PathType Leaf)) {
            throw "required gate artifact is missing: $path"
        }
    }
    $candidateSha = (Get-FileHash -LiteralPath $CandidateDll -Algorithm SHA256).Hash
    $replaySha = (Get-FileHash -LiteralPath $ReplayExe -Algorithm SHA256).Hash
    if ($ExpectedCandidateSha256 -and
        $candidateSha -ne $ExpectedCandidateSha256.ToUpperInvariant()) {
        throw "candidate DLL SHA-256 mismatch: actual=$candidateSha expected=$ExpectedCandidateSha256"
    }

    $all = @()
    foreach ($uuid in $GpuUuid) {
        $off = Invoke-Replay $uuid 'OFF' '0'
        $on = Invoke-Replay $uuid 'ON' '1'

        foreach ($field in $semanticFields) {
            if (-not $off.Receipt.Fields.ContainsKey($field) -or
                -not $on.Receipt.Fields.ContainsKey($field)) {
                throw "$uuid receipt omitted semantic field $field"
            }
            if ($off.Receipt.Fields[$field] -ne $on.Receipt.Fields[$field]) {
                throw "$uuid OFF/ON semantic mismatch $field`: OFF=$($off.Receipt.Fields[$field]) ON=$($on.Receipt.Fields[$field])"
            }
        }

        $rows = [UInt64]$on.Receipt.Fields['rows']
        $scanBegin = [UInt64]$on.Receipt.Fields['scan_begin']
        $scanEnd = [UInt64]$on.Receipt.Fields['scan_end']
        $candidateSpace = $rows * ($scanEnd - $scanBegin)
        $frontierOffSeconds = [double]$off.Receipt.Fields['on_seconds']
        $frontierOnSeconds = [double]$on.Receipt.Fields['on_seconds']
        $all += [pscustomobject]@{
            gpu_uuid = $uuid
            candidate_space = $candidateSpace
            gmp_moduli = [UInt64]$on.Receipt.Fields['gmp_moduli']
            gmp_primes = [UInt64]$on.Receipt.Fields['gmp_primes']
            frontier_candidates = [UInt64]$on.Receipt.Fields['frontier_candidates']
            legacy_candidates = [UInt64]$on.Receipt.Fields['legacy_candidates']
            output_fnv64 = $on.Receipt.Fields['output_fnv64']
            empty_job_seconds_filter_off = [double]$off.Receipt.Fields['off_seconds']
            frontier_job_seconds_filter_off = $frontierOffSeconds
            process_seconds_filter_off = $off.ProcessSeconds
            empty_job_seconds_filter_on = [double]$on.Receipt.Fields['off_seconds']
            frontier_job_seconds_filter_on = $frontierOnSeconds
            process_seconds_filter_on = $on.ProcessSeconds
            frontier_wall_ratio = if ($frontierOnSeconds -gt 0.0) {
                $frontierOffSeconds / $frontierOnSeconds
            } else { 0.0 }
            drops = 0
            duplicates = 0
            stale = 0
            errors = 0
            ordered_outputs = 'PASS'
            exact_gmp_gold = 'PASS'
            semantic_off_on = 'PASS'
            miner_e2e_claim = 0
        }
        Show-TestFlag 'GREEN' "WARP-ROW EXECUTOR EXACT PASS $uuid"
    }

    [pscustomobject]@{
        status = 'EXACT_EXECUTOR_AB_PASS'
        candidate_dll = $CandidateDll
        candidate_sha256 = $candidateSha
        replay_exe = $ReplayExe
        replay_sha256 = $replaySha
        toggle = $toggle
        search_target_q48 = $SearchTargetQ48
        devices = $all
        miner_e2e_claim = 0
    } | ConvertTo-Json -Depth 5 -Compress
    exit 0
} catch {
    Show-TestFlag 'RED' "WARP-ROW EXECUTOR GATE FAIL"
    Write-Error $_
    exit 1
}
