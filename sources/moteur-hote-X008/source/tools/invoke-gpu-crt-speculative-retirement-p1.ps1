[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$ManifestPath,
    [switch]$DryCreateOnly
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$bootstrapHash = {
    param([string]$Path)
    $stream = [IO.File]::OpenRead($Path)
    try {
        $sha = [Security.Cryptography.SHA256]::Create()
        try { return ([BitConverter]::ToString($sha.ComputeHash($stream))).Replace('-','') }
        finally { $sha.Dispose() }
    } finally { $stream.Dispose() }
}
$manifestItem = Get-Item -LiteralPath $ManifestPath -ErrorAction Stop
if ($manifestItem.Length -gt 262144) { throw 'Manifest is oversized' }
$manifest = Get-Content -LiteralPath $ManifestPath -Raw -ErrorAction Stop | ConvertFrom-Json
$manifestHash = & $bootstrapHash $ManifestPath
$bootstrap = Join-Path $PSScriptRoot 'gpu-crt-speculative-retirement-p1-control-common.ps1'
if ((& $bootstrapHash $PSCommandPath) -cne ([string]$manifest.sealed.controllerScriptSha256).ToUpperInvariant()) { throw 'Controller self-seal mismatch' }
if ((& $bootstrapHash $bootstrap) -cne ([string]$manifest.sealed.commonScriptSha256).ToUpperInvariant()) { throw 'Common-script bootstrap seal mismatch' }
if ((& $bootstrapHash ([string]$manifest.deadmanScript)) -cne ([string]$manifest.sealed.deadmanScriptSha256).ToUpperInvariant()) { throw 'Deadman-script bootstrap seal mismatch' }
$runRoot = [IO.Path]::GetFullPath([string]$manifest.runRoot)
if ([IO.Directory]::Exists($runRoot) -or [IO.File]::Exists($runRoot)) { throw "Fresh run directory already exists: $runRoot" }
[IO.Directory]::CreateDirectory($runRoot) | Out-Null
$manifestCopy = Join-Path $runRoot 'sealed-manifest.json'
[IO.File]::Copy([IO.Path]::GetFullPath($ManifestPath), $manifestCopy, $false)
if ((& $bootstrapHash $manifestCopy) -cne $manifestHash) { throw 'Copied manifest bootstrap hash mismatch' }
. $bootstrap

Assert-P1Manifest $manifest
Assert-P1 ((Get-P1Sha256 $bootstrap) -ceq ([string]$manifest.sealed.commonScriptSha256).ToUpperInvariant()) 'Common-script seal mismatch'
Assert-P1 ((Get-P1Sha256 ([string]$manifest.deadmanScript)) -ceq ([string]$manifest.sealed.deadmanScriptSha256).ToUpperInvariant()) 'Deadman-script seal mismatch'

$statePath = Join-Path $runRoot 'control-state.json'
$stdinPath = Join-Path $runRoot 'replay.stdin.bin'
$stdoutPath = Join-Path $runRoot 'replay.stdout.log'
$stderrPath = Join-Path $runRoot 'replay.stderr.log'
$receiptPath = Join-Path $runRoot 'replay-receipt.txt'
$controllerReceiptPath = Join-Path $runRoot 'controller-receipt.json'
Assert-P1 ((& $bootstrapHash $manifestCopy) -ceq $manifestHash) 'Copied manifest hash mismatch'

$mutexName = 'Local\GapMinerP1.Control.' + [string]$manifest.runId
$completionEventName = 'Local\GapMinerP1.Complete.' + [string]$manifest.runId
$nonce = ([guid]::NewGuid().ToString('N') + [guid]::NewGuid().ToString('N'))
$controllerHandle = Open-P1ProcessHandle ([uint32]$PID)
try { $controllerIdentity = Get-P1HandleIdentity $controllerHandle }
finally { Close-P1Handle $controllerHandle }

$initial = [ordered]@{
    schema = 'gapminer-p1-control-state-v1'
    runId = [string]$manifest.runId
    nonce = $nonce
    current = 'INTENT'
    controllerPid = $PID
    controllerPath = $controllerIdentity.path
    controllerCreationUtc = $controllerIdentity.creationUtc
    deadmanPid = $null
    replayPid = $null
    manifestPath = $manifestCopy
    manifestSha256 = $manifestHash
    transitions = @([ordered]@{
        sequence = 0; from = $null; to = 'INTENT'
        utc = [DateTimeOffset]::UtcNow.ToString('o'); writerPid = $PID
        data = @{ controllerPid=$PID }
    })
}
Write-P1JsonAtomic $statePath $initial

$mutexCreated = $false
$mutex = [Threading.Mutex]::new($false, $mutexName, [ref]$mutexCreated)
Assert-P1 $mutexCreated "Control mutex already exists: $mutexName"
$eventCreated = $false
$completion = [Threading.EventWaitHandle]::new($false, [Threading.EventResetMode]::ManualReset, $completionEventName, [ref]$eventCreated)
Assert-P1 $eventCreated "Completion event already exists: $completionEventName"
$suspendSucceeded = $false
$resumeConfirmed = $false
$replayProcess = $null
$replayIdentity = $null
$deadmanProcess = $null
$hadFailure = $false
$controllerReceipt = [ordered]@{
    schema = 'gapminer-p1-controller-receipt-v1'
    runId = [string]$manifest.runId
    startedUtc = [DateTimeOffset]::UtcNow.ToString('o')
    manifestSha256 = Get-P1Sha256 $ManifestPath
    goldenBefore = @()
    baselineThreads = @{}
    gpuBefore = @()
    gpuSuspended = @()
    gpuResumed = @()
    goldenAfter = @()
    replay = @{}
    failure = $null
    finalState = $null
    endedUtc = $null
}

function Get-ExpectedIdentity([int]$IdentityPid) {
    $match = @($manifest.goldenProcesses | Where-Object { [int]$_.pid -eq $IdentityPid })
    Assert-P1 ($match.Count -eq 1) "Expected identity missing for PID $IdentityPid"
    return $match[0]
}

function Assert-AllGoldenIdentities {
    param([string]$Phase)
    $observed = @()
    foreach ($expected in @($manifest.goldenProcesses)) {
        $handle = Open-P1ProcessHandle ([uint32]$expected.pid)
        try {
            $actual = Assert-P1ProcessIdentityFromHandle $handle $expected "$Phase PID $($expected.pid)"
            $observed += [pscustomobject]@{ pid=[int]$expected.pid; path=$actual.path; creationUtc=$actual.creationUtc }
        } finally { Close-P1Handle $handle }
    }
    return @($observed)
}

function Quote-P1Argument([string]$Value) {
    if ($Value -notmatch '[\s"]') { return $Value }
    return '"' + ($Value -replace '(\\*)"', '$1$1\"' -replace '(\\+)$', '$1$1') + '"'
}

function Start-P1ReplaySuspended {
    param([string[]]$Arguments)
    $stdout = [IO.File]::Open($stdoutPath, [IO.FileMode]::CreateNew, [IO.FileAccess]::Write, [IO.FileShare]::Read)
    $stderr = [IO.File]::Open($stderrPath, [IO.FileMode]::CreateNew, [IO.FileAccess]::Write, [IO.FileShare]::Read)
    $stdin = [IO.File]::Open($stdinPath, [IO.FileMode]::CreateNew, [IO.FileAccess]::ReadWrite, [IO.FileShare]::ReadWrite)
    $environmentPointer = [IntPtr]::Zero
    try {
        foreach ($stream in @($stdin,$stdout,$stderr)) {
            Assert-P1 ([GapMinerP1.Native]::SetHandleInformation($stream.SafeFileHandle.DangerousGetHandle(), 1, 1)) 'Cannot mark replay stdio inheritable'
        }
        $environmentText = ((Get-ChildItem Env: | Where-Object { $_.Name -notlike 'GAPMINER_*' } |
            Sort-Object Name | ForEach-Object { $_.Name + '=' + $_.Value }) -join "`0") + "`0`0"
        $environmentPointer = [Runtime.InteropServices.Marshal]::StringToHGlobalUni($environmentText)
        $startup = New-Object GapMinerP1.STARTUPINFO
        $startup.cb = [Runtime.InteropServices.Marshal]::SizeOf([type][GapMinerP1.STARTUPINFO])
        $startup.dwFlags = 0x00000100
        $startup.hStdInput = $stdin.SafeFileHandle.DangerousGetHandle()
        $startup.hStdOutput = $stdout.SafeFileHandle.DangerousGetHandle()
        $startup.hStdError = $stderr.SafeFileHandle.DangerousGetHandle()
        $information = New-Object GapMinerP1.PROCESS_INFORMATION
        $command = (Quote-P1Argument ([string]$manifest.sealed.replayExe.path)) + ' ' + (($Arguments | ForEach-Object { Quote-P1Argument $_ }) -join ' ')
        $commandBuffer = [Text.StringBuilder]::new($command)
        $flags = [uint32](0x00000004 -bor 0x00000400 -bor 0x08000000) # suspended, Unicode env, no window
        $created = [GapMinerP1.Native]::CreateProcess(
            [string]$manifest.sealed.replayExe.path, $commandBuffer,
            [IntPtr]::Zero, [IntPtr]::Zero, $true, $flags,
            $environmentPointer, $runRoot, [ref]$startup, [ref]$information)
        if (-not $created) { throw "CreateProcess(CREATE_SUSPENDED) failed: $([Runtime.InteropServices.Marshal]::GetLastWin32Error())" }
        return $information
    } finally {
        if ($environmentPointer -ne [IntPtr]::Zero) { [Runtime.InteropServices.Marshal]::FreeHGlobal($environmentPointer) }
        $stdin.Dispose(); $stdout.Dispose(); $stderr.Dispose()
    }
}

function Resume-P1Golden {
    param([string]$ClaimedBy)
    Enter-P1Mutex $mutex
    try {
        $state = Read-P1State $statePath
        if ([string]$state.current -in @('RESUMED','DEADMAN_RESUMED')) {
            $script:resumeConfirmed = $true
            [void]$completion.Set()
            return
        }
        if ([string]$state.current -eq 'ARMED') {
            $expectedRecovery = Get-ExpectedIdentity ([int]$manifest.suspendPid)
            $recoveryHandle = Open-P1ProcessHandle ([uint32]$manifest.suspendPid) -SuspendResume
            try { Assert-P1ProcessIdentityFromHandle $recoveryHandle $expectedRecovery 'controller crash-window target' | Out-Null }
            finally { Close-P1Handle $recoveryHandle }
            $recoveryThreads = @(Get-P1ThreadEvidence ([uint32]$manifest.suspendPid))
            Assert-P1 ([bool]($recoveryThreads | Where-Object { $_.suspendCount -gt 0 })) 'ARMED state has no physical suspend to recover'
            Write-P1StateTransitionUnlocked $statePath @('ARMED') 'SUSPEND_SUCCEEDED' @{ recoveredPhysicalCrashWindow=$true } | Out-Null
            $state = Read-P1State $statePath
        }
        Assert-P1 ([string]$state.current -in @('SUSPEND_SUCCEEDED','TEST_STARTED','TEST_ENDED','TIMEOUT','RESUME_CLAIMED')) 'Resume is forbidden before SUSPEND_SUCCEEDED'
        if ([string]$state.current -ne 'RESUME_CLAIMED') {
            Write-P1StateTransitionUnlocked $statePath @('SUSPEND_SUCCEEDED','TEST_STARTED','TEST_ENDED','TIMEOUT') 'RESUME_CLAIMED' @{ claimant=$ClaimedBy } | Out-Null
        }
        $expected = Get-ExpectedIdentity ([int]$manifest.suspendPid)
        $handle = Open-P1ProcessHandle ([uint32]$manifest.suspendPid) -SuspendResume
        try {
            Assert-P1ProcessIdentityFromHandle $handle $expected 'resume target' | Out-Null
            $suspended = @(Get-P1ThreadEvidence ([uint32]$manifest.suspendPid) | Where-Object { $_.suspendCount -gt 0 })
            if ($suspended.Count -gt 0) { Invoke-P1NtResume $handle }
            Assert-P1ProcessIdentityFromHandle $handle $expected 'post-resume target' | Out-Null
        } finally { Close-P1Handle $handle }
        Assert-P1NotSuspended ([uint32]$manifest.suspendPid) 'post-resume target' | Out-Null
        Write-P1StateTransitionUnlocked $statePath @('RESUME_CLAIMED') 'RESUMED' @{ claimant=$ClaimedBy } | Out-Null
        $script:resumeConfirmed = $true
        # Publish completion while the mutex still excludes the deadman. It can
        # wake immediately, then observe the already-durable terminal state.
        [void]$completion.Set()
    } finally { $mutex.ReleaseMutex() }
}

function Stop-P1ReplayAfterSafetyLimit {
    param([switch]$Immediate)
    if ($null -eq $script:replayProcess) { return }
    try { if ($script:replayProcess.HasExited) { return } } catch { return }
    Assert-P1 ($null -ne $script:replayIdentity) 'A live replay lacks handle identity; refusing an unverified termination'
    $created = [DateTimeOffset]::Parse([string]$script:replayIdentity.creationUtc)
    $remaining = $created.AddSeconds([int]$manifest.timeoutSeconds) - [DateTimeOffset]::UtcNow
    if (-not $Immediate -and $remaining.TotalMilliseconds -gt 0) {
        [void]$script:replayProcess.WaitForExit([int][Math]::Ceiling($remaining.TotalMilliseconds))
    }
    if ($script:replayProcess.HasExited) { return }
    $goldenIds = @($manifest.goldenProcesses | ForEach-Object { [int]$_.pid })
    Assert-P1 (-not ($goldenIds -contains [int]$script:replayProcess.Id)) 'Refusing to terminate a golden PID'
    $handle = Open-P1ProcessHandle ([uint32]$script:replayProcess.Id) -Terminate
    try {
        $actual = Get-P1HandleIdentity $handle
        Assert-P1 ([string]::Equals($actual.path, [string]$manifest.sealed.replayExe.path, [StringComparison]::OrdinalIgnoreCase)) 'Live child is not the sealed replay EXE'
        Assert-P1 ([string]::Equals($actual.path, [string]$script:replayIdentity.path, [StringComparison]::OrdinalIgnoreCase)) 'Replay child path identity changed'
        Assert-P1 ([DateTimeOffset]::Parse($actual.creationUtc).UtcDateTime.Ticks -eq $created.UtcDateTime.Ticks) 'Replay child creation identity changed'
        Invoke-P1TerminateAndWait $handle
    } finally { Close-P1Handle $handle }
}

function Complete-P1TestStateAfterCleanup {
    Enter-P1Mutex $mutex
    try {
        $state = Read-P1State $statePath
        if ([string]$state.current -eq 'TEST_STARTED') {
            Write-P1StateTransitionUnlocked $statePath @('TEST_STARTED') 'TIMEOUT' @{
                replayPid = if ($null -eq $replayProcess) { $null } else { [int]$replayProcess.Id }
                reason = 'controller-exception-safety-abort'
            } | Out-Null
        }
    } finally { $mutex.ReleaseMutex() }
}

try {
    if ($DryCreateOnly) {
        $dryArguments = @('--device','0','--rows','32','--wave-width','4','--sieve-primes','1000000')
        $createdDry = Start-P1ReplaySuspended $dryArguments
        $dryProcessHandle = $createdDry.hProcess
        $dryThreadHandle = $createdDry.hThread
        try {
            $dryPid = [int]$createdDry.dwProcessId
            $dryIdentity = Get-P1HandleIdentity $dryProcessHandle
            Assert-P1 ([string]::Equals($dryIdentity.path, [string]$manifest.sealed.replayExe.path, [StringComparison]::OrdinalIgnoreCase)) 'Dry-create child is not the sealed replay EXE'
            $dryPidHandle = Open-P1ProcessHandle ([uint32]$dryPid) -Terminate
            try { Assert-P1ProcessIdentityFromHandle $dryPidHandle $dryIdentity 'dry-create child PID identity' | Out-Null }
            finally { Close-P1Handle $dryPidHandle }
            Invoke-P1TerminateAndWait $dryProcessHandle
            Assert-P1 ($null -eq (Get-Process -Id $dryPid -ErrorAction SilentlyContinue)) 'Dry-create child survived handle-bound termination'
            $controllerReceipt.replay = @{
                mode='dry-create-suspended-never-resumed'; pid=$dryPid
                path=$dryIdentity.path; creationUtc=$dryIdentity.creationUtc
                stdin=$stdinPath; stdinBytes=[int64](Get-Item -LiteralPath $stdinPath).Length
                stdout=$stdoutPath; stderr=$stderrPath; terminatedByHandle=$true
            }
        } finally {
            Close-P1Handle $dryThreadHandle
            Close-P1Handle $dryProcessHandle
        }
        return
    }

    # Baseline identity and suspension gates cover every golden PID.
    $controllerReceipt.goldenBefore = @(Assert-AllGoldenIdentities 'baseline')
    foreach ($expected in @($manifest.goldenProcesses)) {
        $controllerReceipt.baselineThreads[[string]$expected.pid] = @(Assert-P1NotSuspended ([uint32]$expected.pid) "baseline PID $($expected.pid)")
    }
    $controllerReceipt.gpuBefore = @(Get-P1GpuSamples $manifest 3 ([int]$manifest.gpu.sampleIntervalSeconds))
    Assert-P1GpuWorking $manifest $controllerReceipt.gpuBefore

    # Arm an independent deadman and wait for its durable ARMED acknowledgement.
    $powerShellExe = Join-Path $PSHOME 'powershell.exe'
    $deadmanArguments = @(
        '-NoProfile','-NonInteractive','-ExecutionPolicy','Bypass','-File',
        [string]$manifest.deadmanScript,
        '-ManifestPath',$manifestCopy,'-StatePath',$statePath,
        '-MutexName',$mutexName,'-CompletionEventName',$completionEventName,
        '-Nonce',$nonce
    ) | ForEach-Object { Quote-P1Argument ([string]$_) }
    $deadmanCommandLine = (Quote-P1Argument $powerShellExe) + ' -WindowStyle Hidden ' + ($deadmanArguments -join ' ')
    $processClass = [wmiclass]'\\.\root\cimv2:Win32_Process'
    $deadmanCreate = $processClass.Create($deadmanCommandLine)
    Assert-P1 ([int]$deadmanCreate.ReturnValue -eq 0) "Independent Win32_Process.Create deadman failed: $($deadmanCreate.ReturnValue)"
    $deadmanProcess = Get-Process -Id ([int]$deadmanCreate.ProcessId) -ErrorAction Stop

    $armedDeadline = [DateTimeOffset]::UtcNow.AddSeconds(20)
    do {
        Start-Sleep -Milliseconds 100
        $state = Read-P1State $statePath
        if ([string]$state.current -eq 'ARMED') { break }
        Assert-P1 (-not $deadmanProcess.HasExited) "Deadman exited before ARMED acknowledgement"
    } while ([DateTimeOffset]::UtcNow -lt $armedDeadline)
    Assert-P1 ([string]$state.current -eq 'ARMED') 'Deadman did not acknowledge ARMED within 20 seconds'
    Assert-P1 ([int]$state.deadmanPid -eq [int]$deadmanProcess.Id) 'Deadman PID acknowledgement mismatch'

    # Suspend under the shared mutex only after ARMED. Identity is revalidated from HANDLE.
    Enter-P1Mutex $mutex
    try {
        $expectedTarget = Get-ExpectedIdentity ([int]$manifest.suspendPid)
        $handle = Open-P1ProcessHandle ([uint32]$manifest.suspendPid) -SuspendResume
        try {
            Assert-P1ProcessIdentityFromHandle $handle $expectedTarget 'suspend target' | Out-Null
            Assert-P1NotSuspended ([uint32]$manifest.suspendPid) 'immediate pre-suspend target' | Out-Null
            $armedState = Read-P1State $statePath
            Assert-P1 ([string]$armedState.current -eq 'ARMED') 'Deadman lease is no longer ARMED'
            Assert-P1 ([string]$armedState.nonce -ceq $nonce) 'Deadman lease nonce mismatch'
            Assert-P1 ([DateTimeOffset]::UtcNow -lt [DateTimeOffset]::Parse([string]$armedState.deadmanLeaseExpiresUtc)) 'Deadman lease expired before suspend'
            $deadmanProcess.Refresh()
            Assert-P1 (-not $deadmanProcess.HasExited) 'Cached deadman process exited before NtSuspendProcess'
            $deadmanExpected = [pscustomobject]@{ path=[string]$armedState.deadmanPath; creationUtc=[string]$armedState.deadmanCreationUtc }
            $deadmanHandle = Open-P1ProcessHandle ([uint32]$armedState.deadmanPid)
            try { Assert-P1ProcessIdentityFromHandle $deadmanHandle $deadmanExpected 'live deadman lease' | Out-Null }
            finally { Close-P1Handle $deadmanHandle }
            Invoke-P1NtSuspend $handle
            # This flag follows the physical side effect immediately; disk/state
            # assertions below are audit evidence, not the recovery lock.
            $suspendSucceeded = $true
            Assert-P1ProcessIdentityFromHandle $handle $expectedTarget 'suspended target' | Out-Null
        } finally { Close-P1Handle $handle }
        $postSuspendThreads = @(Assert-P1Suspended ([uint32]$manifest.suspendPid) 'post-suspend target')
        Write-P1StateTransitionUnlocked $statePath @('ARMED') 'SUSPEND_SUCCEEDED' @{
            targetPid=[int]$manifest.suspendPid
            positiveSuspendThreadCount=@($postSuspendThreads | Where-Object { $_.suspendCount -gt 0 }).Count
        } | Out-Null
    } finally { $mutex.ReleaseMutex() }

    $controllerReceipt.gpuSuspended = @(Wait-P1GpuQuiescent $manifest $controllerReceipt.gpuBefore 10)

    # The target must still be this exact golden process and physically
    # suspended immediately before the replay acquires the GPU.
    $expectedTarget = Get-ExpectedIdentity ([int]$manifest.suspendPid)
    $handle = Open-P1ProcessHandle ([uint32]$manifest.suspendPid) -SuspendResume
    try { Assert-P1ProcessIdentityFromHandle $handle $expectedTarget 'pre-replay suspended target' | Out-Null }
    finally { Close-P1Handle $handle }
    $preReplayThreads = @(Get-P1ThreadEvidence ([uint32]$manifest.suspendPid))
    Assert-P1 (-not ($preReplayThreads | Where-Object { [uint32]$_.suspendCount -ne 1 })) 'Every golden target thread must have exact ThreadSuspendCount=1 before replay'

    # Launch only the sealed replay, with a clean GAPMINER_* child environment.
    $arguments = @(
        '--crt-file',[string]$manifest.sealed.crtFile.path,
        '--receipt',$receiptPath,
        '--device','0','--rows','32','--wave-width','4','--sieve-primes','1000000',
        '--origin',[string]$manifest.replay.origin,
        '--hash-hex',[string]$manifest.replay.hashHex
    )
    if ($null -ne $manifest.sealed.pariDll -and -not [string]::IsNullOrWhiteSpace([string]$manifest.sealed.pariDll.path)) {
        $arguments += @('--pari-dll',[string]$manifest.sealed.pariDll.path)
    }
    # Pre-arm orphan discovery before CreateProcess. If the controller is
    # hard-killed in the few instructions between creation and TEST_STARTED,
    # the deadman can still identify the inert suspended child by parent/path/time.
    Enter-P1Mutex $mutex
    try {
        $launchState = Read-P1State $statePath
        Assert-P1 ([string]$launchState.current -eq 'SUSPEND_SUCCEEDED') 'Replay launch requires SUSPEND_SUCCEEDED'
        foreach ($pair in @{
            replayLaunchIntentUtc=[DateTimeOffset]::UtcNow.ToString('o')
            replayControllerPid=$PID
            replayExpectedPath=[string]$manifest.sealed.replayExe.path
        }.GetEnumerator()) {
            if ($null -ne $launchState.PSObject.Properties[$pair.Key]) { $launchState.($pair.Key) = $pair.Value }
            else { $launchState | Add-Member -NotePropertyName $pair.Key -NotePropertyValue $pair.Value }
        }
        Write-P1JsonAtomic $statePath $launchState
    } finally { $mutex.ReleaseMutex() }
    $createdReplay = Start-P1ReplaySuspended $arguments
    $replayProcessHandle = $createdReplay.hProcess
    $replayThreadHandle = $createdReplay.hThread
    $replayPublished = $false
    $replayResumed = $false
    try {
        $replayProcess = Get-Process -Id ([int]$createdReplay.dwProcessId) -ErrorAction Stop
        Assert-P1 (-not (@($manifest.goldenProcesses | ForEach-Object { [int]$_.pid }) -contains [int]$replayProcess.Id)) 'Replay PID collides with a golden PID'
        $replayIdentity = Get-P1HandleIdentity $replayProcessHandle
        Assert-P1 ([string]::Equals($replayIdentity.path, [string]$manifest.sealed.replayExe.path, [StringComparison]::OrdinalIgnoreCase)) 'CREATE_SUSPENDED replay path mismatch'
        Enter-P1Mutex $mutex
        try {
            Write-P1StateTransitionUnlocked $statePath @('SUSPEND_SUCCEEDED') 'TEST_STARTED' -RootData @{
                replayPid=[int]$replayProcess.Id; replayPath=$replayIdentity.path; replayCreationUtc=$replayIdentity.creationUtc
            } -Data @{
                replayPid=[int]$replayProcess.Id; replayPath=$replayIdentity.path; replayCreationUtc=$replayIdentity.creationUtc
                ownership='controller-created-suspended'; primaryThreadId=[int]$createdReplay.dwThreadId
            } | Out-Null
            $replayPublished = $true
        } finally { $mutex.ReleaseMutex() }
        $previousSuspendCount = [GapMinerP1.Native]::ResumeThread($replayThreadHandle)
        Assert-P1 ($previousSuspendCount -ne [uint32]::MaxValue) "ResumeThread failed: $([Runtime.InteropServices.Marshal]::GetLastWin32Error())"
        Assert-P1 ($previousSuspendCount -eq 1) "Unexpected CREATE_SUSPENDED primary-thread count: $previousSuspendCount"
        $replayResumed = $true
    } finally {
        try {
            if (-not ($replayPublished -and $replayResumed)) {
                Invoke-P1TerminateAndWait $replayProcessHandle
            }
        } finally {
            Close-P1Handle $replayThreadHandle
            Close-P1Handle $replayProcessHandle
        }
    }

    $completed = $replayProcess.WaitForExit([int]$manifest.timeoutSeconds * 1000)
    if (-not $completed) {
        # The only process this controller is ever allowed to terminate is its own replay child.
        Assert-P1 (-not (@($manifest.goldenProcesses | ForEach-Object { [int]$_.pid }) -contains [int]$replayProcess.Id)) 'Refusing to terminate a golden PID'
        $killHandle = Open-P1ProcessHandle ([uint32]$replayProcess.Id) -Terminate
        try {
            $killIdentity = Get-P1HandleIdentity $killHandle
            Assert-P1 ([string]::Equals($killIdentity.path, $replayIdentity.path, [StringComparison]::OrdinalIgnoreCase)) 'Replay path changed before timeout termination'
            Assert-P1 ([DateTimeOffset]::Parse($killIdentity.creationUtc).UtcDateTime.Ticks -eq [DateTimeOffset]::Parse($replayIdentity.creationUtc).UtcDateTime.Ticks) 'Replay creation time changed before timeout termination'
            Invoke-P1TerminateAndWait $killHandle
        } finally { Close-P1Handle $killHandle }
        Enter-P1Mutex $mutex
        try { Write-P1StateTransitionUnlocked $statePath @('TEST_STARTED') 'TIMEOUT' @{ replayPid=[int]$replayProcess.Id; seconds=180 } | Out-Null }
        finally { $mutex.ReleaseMutex() }
    } else {
        Enter-P1Mutex $mutex
        try { Write-P1StateTransitionUnlocked $statePath @('TEST_STARTED') 'TEST_ENDED' @{ replayPid=[int]$replayProcess.Id; exitCode=[int]$replayProcess.ExitCode } | Out-Null }
        finally { $mutex.ReleaseMutex() }
    }
    $controllerReceipt.replay = @{
        pid=[int]$replayProcess.Id; path=$replayIdentity.path; creationUtc=$replayIdentity.creationUtc
        timedOut=(-not $completed); exitCode=[int]$replayProcess.ExitCode
        stdin=$stdinPath; stdinBytes=[int64](Get-Item -LiteralPath $stdinPath).Length
        stdout=$stdoutPath; stderr=$stderrPath; receipt=$receiptPath
    }
    Assert-P1 $completed 'Replay exceeded the 180-second safety limit'
    Assert-P1 ([int]$replayProcess.ExitCode -eq 0) "Replay exited with code $($replayProcess.ExitCode)"
    Assert-P1 (Test-Path -LiteralPath $receiptPath -PathType Leaf) 'Replay receipt was not produced'
    Assert-P1 ((Get-Item -LiteralPath $receiptPath).Length -gt 0) 'Replay receipt is empty'

    Resume-P1Golden 'controller'
    $controllerReceipt.goldenAfter = @(Assert-AllGoldenIdentities 'post-resume')
    foreach ($expected in @($manifest.goldenProcesses)) {
        Assert-P1NotSuspended ([uint32]$expected.pid) "post-resume PID $($expected.pid)" | Out-Null
    }
    $controllerReceipt.gpuResumed = @(Wait-P1GpuWorking $manifest 10)
} catch {
    $hadFailure = $true
    $controllerReceipt.failure = [string]$_.Exception.Message
    throw
} finally {
    try {
        Stop-P1ReplayAfterSafetyLimit -Immediate:$hadFailure
    } finally {
        try {
            try {
                if ($hadFailure) { Complete-P1TestStateAfterCleanup }
            } finally {
                if ($suspendSucceeded -and -not $resumeConfirmed) { Resume-P1Golden 'controller-finally' }
            }
        } finally {
            if (-not $suspendSucceeded -and -not $resumeConfirmed) {
                try {
                    Enter-P1Mutex $mutex
                    try { [void]$completion.Set() } finally { $mutex.ReleaseMutex() }
                } catch {}
            }
            try {
                $final = Read-P1State $statePath
                $controllerReceipt.finalState = [string]$final.current
            } catch { $controllerReceipt.finalState = '<unreadable>' }
            $controllerReceipt.endedUtc = [DateTimeOffset]::UtcNow.ToString('o')
            Write-P1JsonAtomic $controllerReceiptPath $controllerReceipt
            $completion.Dispose()
            $mutex.Dispose()
        }
    }
}
