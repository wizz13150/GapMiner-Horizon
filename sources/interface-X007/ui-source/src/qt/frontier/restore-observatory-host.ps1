[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string] $RuntimeDirectory,

    [Parameter(Mandatory = $true)]
    [string] $StateDirectory,

    [Parameter(Mandatory = $true)]
    [ValidatePattern('^[0-9a-fA-F]{64}$')]
    [string] $ExpectedBundleId,

    [Parameter(Mandatory = $true)]
    [string] $DaemonTaskName,

    [Parameter(Mandatory = $true)]
    [string] $ObservatoryTaskName,

    [Parameter(Mandatory = $true)]
    [string] $ScreenshotPath,

    [Parameter(Mandatory = $true)]
    [string] $EvidencePath,

    [Parameter(Mandatory = $true)]
    [string] $ProofPath,

    [string] $SupersededObservatoryTaskName,

    [string] $SupersededRuntimeDirectory,

    [switch] $RequireLegacyWalletPreserved
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$runtime = [IO.Path]::GetFullPath($RuntimeDirectory)
$state = [IO.Path]::GetFullPath($StateDirectory)
$screenshot = [IO.Path]::GetFullPath($ScreenshotPath)
$evidence = [IO.Path]::GetFullPath($EvidencePath)
$proof = [IO.Path]::GetFullPath($ProofPath)
$ExpectedBundleId = $ExpectedBundleId.ToLowerInvariant()
$userId = "$env:COMPUTERNAME\$env:USERNAME"
$expectedGenesis = '44bbd1908c09ebeb2c420698d8443f75ead2b51d642b02efe2d82d8e32d22db6'

function ConvertTo-WindowsCommandLineArgument([string] $Value)
{
    if ($Value.Length -gt 0 -and $Value -notmatch '[\s"]') {
        return $Value
    }
    $builder = [Text.StringBuilder]::new()
    [void]$builder.Append('"')
    $backslashes = 0
    foreach ($character in $Value.ToCharArray()) {
        if ($character -eq '\') {
            ++$backslashes
            continue
        }
        if ($character -eq '"') {
            [void]$builder.Append(('\' * (2 * $backslashes + 1))).Append('"')
            $backslashes = 0
            continue
        }
        if ($backslashes -gt 0) {
            [void]$builder.Append(('\' * $backslashes))
            $backslashes = 0
        }
        [void]$builder.Append($character)
    }
    if ($backslashes -gt 0) {
        [void]$builder.Append(('\' * (2 * $backslashes)))
    }
    [void]$builder.Append('"')
    return $builder.ToString()
}

foreach ($path in @(
    (Join-Path $runtime 'gapcoin-frontier.exe'),
    (Join-Path $runtime 'gapcoind.exe'),
    (Join-Path $runtime 'gapcoin-cli.exe'),
    (Join-Path $runtime 'runtime-manifest-v2.json')
)) {
    if (-not (Test-Path -LiteralPath $path -PathType Leaf)) {
        throw "Required runtime file is absent: $path"
    }
}
foreach ($output in @($screenshot, $evidence, $proof)) {
    if (Test-Path -LiteralPath $output) {
        throw "Create-only recovery output already exists: $output"
    }
    $parent = Split-Path -Parent $output
    if (-not (Test-Path -LiteralPath $parent)) {
        [void](New-Item -ItemType Directory -Path $parent)
    }
}
if (-not (Test-Path -LiteralPath $state)) {
    [void](New-Item -ItemType Directory -Path $state)
}

$legacyPath = 'C:\Program Files\Gapcoin\gapcoin-qt.exe'
$legacyBefore = @(Get-CimInstance Win32_Process | Where-Object {
    $_.Name -eq 'gapcoin-qt.exe' -and $_.ExecutablePath -eq $legacyPath
})
if ($RequireLegacyWalletPreserved -and $legacyBefore.Count -ne 1) {
    throw "Expected exactly one legacy wallet before recovery; found $($legacyBefore.Count)"
}
$legacyBeforeListeners = @()
if ($legacyBefore.Count -eq 1) {
    $legacyBeforeListeners = @(Get-NetTCPConnection -OwningProcess $legacyBefore[0].ProcessId -ErrorAction SilentlyContinue |
        Sort-Object State, LocalPort |
        Select-Object State, LocalAddress, LocalPort, RemoteAddress, RemotePort)
}

# Verify the exact payload before executing any of it. The manifest itself is
# deliberately outside the payload digest and records the canonical entry order.
$manifestPath = Join-Path $runtime 'runtime-manifest-v2.json'
$manifest = Get-Content -Raw -LiteralPath $manifestPath | ConvertFrom-Json
if ([string]$manifest.bundle_id -ne $ExpectedBundleId) {
    throw "Runtime manifest bundle mismatch: $($manifest.bundle_id)"
}
$canonical = [Text.StringBuilder]::new()
foreach ($entry in @($manifest.files)) {
    $candidate = [IO.Path]::GetFullPath((Join-Path $runtime ([string]$entry.path).Replace('/', '\')))
    if (-not $candidate.StartsWith($runtime + [IO.Path]::DirectorySeparatorChar,
                                  [StringComparison]::OrdinalIgnoreCase)) {
        throw "Manifest path escapes runtime: $($entry.path)"
    }
    $item = Get-Item -LiteralPath $candidate
    $hash = (Get-FileHash -Algorithm SHA256 -LiteralPath $candidate).Hash.ToLowerInvariant()
    if ([int64]$item.Length -ne [int64]$entry.size -or $hash -ne [string]$entry.sha256) {
        throw "Runtime entry verification failed: $($entry.path)"
    }
    [void]$canonical.Append([string]$entry.path).Append("`0").Append([int64]$entry.size).
        Append("`0").Append($hash).Append("`n")
}
$sha = [Security.Cryptography.SHA256]::Create()
try {
    $digest = $sha.ComputeHash([Text.Encoding]::UTF8.GetBytes($canonical.ToString()))
}
finally {
    $sha.Dispose()
}
$derivedBundleId = ([BitConverter]::ToString($digest).Replace('-', '')).ToLowerInvariant()
if ($derivedBundleId -ne $ExpectedBundleId) {
    throw "Derived runtime bundle mismatch: $derivedBundleId"
}

$daemonExe = Join-Path $runtime 'gapcoind.exe'
$cliExe = Join-Path $runtime 'gapcoin-cli.exe'
$observatoryExe = Join-Path $runtime 'gapcoin-frontier.exe'

foreach ($taskName in @($DaemonTaskName, $ObservatoryTaskName)) {
    if (Get-ScheduledTask -TaskName $taskName -ErrorAction SilentlyContinue) {
        Stop-ScheduledTask -TaskName $taskName -ErrorAction SilentlyContinue
        Unregister-ScheduledTask -TaskName $taskName -Confirm:$false
    }
}
foreach ($process in @(Get-CimInstance Win32_Process | Where-Object {
    $_.ExecutablePath -in @($daemonExe, $observatoryExe)
})) {
    Stop-Process -Id $process.ProcessId -Force
}

$principal = New-ScheduledTaskPrincipal -UserId $userId -LogonType Interactive -RunLevel Limited
$trigger = New-ScheduledTaskTrigger -AtLogOn -User $userId
$settings = New-ScheduledTaskSettingsSet -RestartCount 999 `
    -RestartInterval (New-TimeSpan -Minutes 1) `
    -ExecutionTimeLimit ([TimeSpan]::Zero) `
    -MultipleInstances IgnoreNew
$daemonArguments = (@(
    '-testnet',
    "-datadir=$state",
    '-server=1',
    '-rpcbind=127.0.0.1',
    '-rpcallowip=127.0.0.1',
    '-rpcport=41397',
    '-port=42569',
    '-networkactive=0',
    '-listen=0',
    '-discover=0',
    '-dnsseed=0',
    '-natpmp=0',
    '-disablewallet=1',
    '-printtoconsole=0'
) | ForEach-Object { ConvertTo-WindowsCommandLineArgument $_ }) -join ' '
$daemonAction = New-ScheduledTaskAction -Execute $daemonExe -Argument $daemonArguments -WorkingDirectory $runtime
[void](Register-ScheduledTask -TaskName $DaemonTaskName -Action $daemonAction `
    -Trigger $trigger -Principal $principal -Settings $settings)
Start-ScheduledTask -TaskName $DaemonTaskName

$ready = $false
$lastRpcError = ''
$savedErrorActionPreference = $ErrorActionPreference
$ErrorActionPreference = 'Continue'
for ($attempt = 0; $attempt -lt 120; ++$attempt) {
    Start-Sleep -Milliseconds 500
    $rawChain = & $cliExe -testnet "-datadir=$state" -rpcclienttimeout=3 getblockchaininfo 2>&1
    if ($LASTEXITCODE -eq 0) {
        $ready = $true
        break
    }
    $lastRpcError = $rawChain -join "`n"
}
$ErrorActionPreference = $savedErrorActionPreference
if (-not $ready) {
    throw "Frontier RPC did not become ready: $lastRpcError"
}

$chain = ($rawChain -join "`n") | ConvertFrom-Json
$genesis = ((& $cliExe -testnet "-datadir=$state" getblockhash 0) -join "`n").Trim()
$network = ((& $cliExe -testnet "-datadir=$state" getnetworkinfo) -join "`n") | ConvertFrom-Json
$peerPayload = ((& $cliExe -testnet "-datadir=$state" getpeerinfo) -join "`n") | ConvertFrom-Json
$peers = @($peerPayload | Where-Object { $null -ne $_ })
$mining = ((& $cliExe -testnet "-datadir=$state" getmininginfo) -join "`n") | ConvertFrom-Json
$rpc = ((& $cliExe -testnet "-datadir=$state" getrpcinfo) -join "`n") | ConvertFrom-Json
if ($chain.chain -ne 'test' -or $genesis -ne $expectedGenesis) {
    throw "Frontier chain identity rejected: chain=$($chain.chain) genesis=$genesis"
}
if ([bool]$network.networkactive -or [int64]$network.connections -ne 0 -or $peers.Count -ne 0) {
    throw 'Frontier isolation contract failed: P2P state is not exactly disabled/empty'
}

# Only replace the known obsolete Observatory after the new RPC endpoint is proven.
if ($SupersededObservatoryTaskName) {
    if (Get-ScheduledTask -TaskName $SupersededObservatoryTaskName -ErrorAction SilentlyContinue) {
        Stop-ScheduledTask -TaskName $SupersededObservatoryTaskName -ErrorAction SilentlyContinue
        Unregister-ScheduledTask -TaskName $SupersededObservatoryTaskName -Confirm:$false
    }
}
if ($SupersededRuntimeDirectory) {
    $superseded = [IO.Path]::GetFullPath($SupersededRuntimeDirectory)
    foreach ($process in @(Get-CimInstance Win32_Process | Where-Object {
        $_.Name -eq 'gapcoin-frontier.exe' -and
        $_.ExecutablePath -and
        $_.ExecutablePath.StartsWith($superseded + [IO.Path]::DirectorySeparatorChar,
                                    [StringComparison]::OrdinalIgnoreCase)
    })) {
        Stop-Process -Id $process.ProcessId -Force
    }
}

$observatoryArguments = (@(
    '--cli', $cliExe,
    '--datadir', $state,
    '--screenshot', $screenshot,
    '--evidence', $evidence
) | ForEach-Object { ConvertTo-WindowsCommandLineArgument $_ }) -join ' '
$observatoryAction = New-ScheduledTaskAction -Execute $observatoryExe `
    -Argument $observatoryArguments -WorkingDirectory $runtime
[void](Register-ScheduledTask -TaskName $ObservatoryTaskName -Action $observatoryAction `
    -Trigger $trigger -Principal $principal -Settings $settings)
Start-ScheduledTask -TaskName $ObservatoryTaskName

$uiReady = $false
for ($attempt = 0; $attempt -lt 120; ++$attempt) {
    Start-Sleep -Milliseconds 500
    $ui = @(Get-CimInstance Win32_Process | Where-Object {
        $_.Name -eq 'gapcoin-frontier.exe' -and $_.ExecutablePath -eq $observatoryExe
    })
    if ($ui.Count -eq 1 -and
        (Test-Path -LiteralPath $screenshot) -and
        (Test-Path -LiteralPath $evidence)) {
        $uiReady = $true
        break
    }
}
if (-not $uiReady) {
    throw 'The visible Observatory or its create-only evidence did not appear in 60 seconds'
}

$daemon = @(Get-CimInstance Win32_Process | Where-Object {
    $_.Name -eq 'gapcoind.exe' -and $_.ExecutablePath -eq $daemonExe
})
if ($daemon.Count -ne 1) {
    throw "Expected exactly one isolated Frontier daemon; found $($daemon.Count)"
}
$ui = @(Get-CimInstance Win32_Process | Where-Object {
    $_.Name -eq 'gapcoin-frontier.exe' -and $_.ExecutablePath -eq $observatoryExe
})
$rpcListeners = @(Get-NetTCPConnection -State Listen -OwningProcess $daemon[0].ProcessId -ErrorAction SilentlyContinue |
    Sort-Object LocalPort | Select-Object LocalAddress, LocalPort, OwningProcess)
$p2pListeners = @(Get-NetTCPConnection -State Listen -LocalPort 42569 -ErrorAction SilentlyContinue)
if ($rpcListeners.Count -ne 1 -or
    [int]$rpcListeners[0].LocalPort -ne 41397 -or
    $rpcListeners[0].LocalAddress -notin @('127.0.0.1', '::1') -or
    $p2pListeners.Count -ne 0) {
    throw 'Loopback-only RPC/P2P listener contract failed'
}

$legacyAfter = @(Get-CimInstance Win32_Process | Where-Object {
    $_.Name -eq 'gapcoin-qt.exe' -and $_.ExecutablePath -eq $legacyPath
})
$legacyPreserved = if ($legacyBefore.Count -eq 1 -and $legacyAfter.Count -eq 1) {
    $legacyBefore[0].ProcessId -eq $legacyAfter[0].ProcessId
} else {
    $legacyBefore.Count -eq 0 -and $legacyAfter.Count -eq 0
}
if ($RequireLegacyWalletPreserved -and -not $legacyPreserved) {
    throw 'Legacy wallet identity changed during Frontier recovery'
}
$legacyAfterListeners = @()
if ($legacyAfter.Count -eq 1) {
    $legacyAfterListeners = @(Get-NetTCPConnection -OwningProcess $legacyAfter[0].ProcessId -ErrorAction SilentlyContinue |
        Sort-Object State, LocalPort |
        Select-Object State, LocalAddress, LocalPort, RemoteAddress, RemotePort)
}

$proofObject = [ordered]@{
    schema = 'gapcoin-frontier-observatory-recovery-proof-v2'
    observed_utc = [DateTime]::UtcNow.ToString('o')
    host = $env:COMPUTERNAME
    user = $userId
    runtime_bundle_id = $derivedBundleId
    runtime_manifest_sha256 = (Get-FileHash -Algorithm SHA256 -LiteralPath $manifestPath).Hash.ToLowerInvariant()
    observatory_sha256 = (Get-FileHash -Algorithm SHA256 -LiteralPath $observatoryExe).Hash.ToLowerInvariant()
    daemon_sha256 = (Get-FileHash -Algorithm SHA256 -LiteralPath $daemonExe).Hash.ToLowerInvariant()
    cli_sha256 = (Get-FileHash -Algorithm SHA256 -LiteralPath $cliExe).Hash.ToLowerInvariant()
    frontier = [ordered]@{
        daemon_pid = $daemon[0].ProcessId
        daemon_session_id = $daemon[0].SessionId
        observatory_pid = $ui[0].ProcessId
        observatory_session_id = $ui[0].SessionId
        daemon_task = $DaemonTaskName
        daemon_task_state = [string](Get-ScheduledTask -TaskName $DaemonTaskName).State
        observatory_task = $ObservatoryTaskName
        observatory_task_state = [string](Get-ScheduledTask -TaskName $ObservatoryTaskName).State
        state_directory = $state
        rpc_listeners = $rpcListeners
        p2p_listener_count = $p2pListeners.Count
        getblockchaininfo = $chain
        getblockhash_0 = $genesis
        getnetworkinfo = $network
        getpeerinfo = $peers
        getmininginfo = $mining
        getrpcinfo = $rpc
    }
    legacy_wallet = [ordered]@{
        required = [bool]$RequireLegacyWalletPreserved
        preserved = $legacyPreserved
        pid = if ($legacyAfter.Count -eq 1) { $legacyAfter[0].ProcessId } else { $null }
        executable = if ($legacyAfter.Count -eq 1) { $legacyAfter[0].ExecutablePath } else { $null }
        listeners_before = $legacyBeforeListeners
        listeners_after = $legacyAfterListeners
        policy = 'Frontier does not reuse, stop, reconfigure, or bind the legacy wallet datadir or ports.'
    }
    artifacts = [ordered]@{
        screenshot = $screenshot
        screenshot_sha256 = (Get-FileHash -Algorithm SHA256 -LiteralPath $screenshot).Hash.ToLowerInvariant()
        observatory_rpc_evidence = $evidence
        observatory_rpc_evidence_sha256 = (Get-FileHash -Algorithm SHA256 -LiteralPath $evidence).Hash.ToLowerInvariant()
    }
}
$proofJson = $proofObject | ConvertTo-Json -Depth 12
[IO.File]::WriteAllText($proof, $proofJson, [Text.UTF8Encoding]::new($false))

[ordered]@{
    host = $env:COMPUTERNAME
    runtime_bundle_id = $derivedBundleId
    frontier_daemon_pid = $daemon[0].ProcessId
    frontier_observatory_pid = $ui[0].ProcessId
    frontier_session_id = $ui[0].SessionId
    rpc = "$($rpcListeners[0].LocalAddress):$($rpcListeners[0].LocalPort)"
    chain = $chain.chain
    blocks = $chain.blocks
    headers = $chain.headers
    genesis = $genesis
    networkactive = [bool]$network.networkactive
    connections = [int64]$network.connections
    peer_records = $peers.Count
    legacy_wallet_preserved = $legacyPreserved
    legacy_wallet_pid = if ($legacyAfter.Count -eq 1) { $legacyAfter[0].ProcessId } else { $null }
    screenshot = $screenshot
    screenshot_sha256 = $proofObject.artifacts.screenshot_sha256
    proof = $proof
    proof_sha256 = (Get-FileHash -Algorithm SHA256 -LiteralPath $proof).Hash.ToLowerInvariant()
} | ConvertTo-Json
