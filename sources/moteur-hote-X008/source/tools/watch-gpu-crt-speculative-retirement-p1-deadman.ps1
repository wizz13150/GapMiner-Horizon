[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$ManifestPath,
    [Parameter(Mandatory)][string]$StatePath,
    [Parameter(Mandatory)][string]$MutexName,
    [Parameter(Mandatory)][string]$CompletionEventName,
    [Parameter(Mandatory)][string]$Nonce
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$manifestItem = Get-Item -LiteralPath $ManifestPath -ErrorAction Stop
if ($manifestItem.Length -gt 262144) { throw 'Manifest is oversized' }
$manifest = Get-Content -LiteralPath $ManifestPath -Raw | ConvertFrom-Json
$stateItem = Get-Item -LiteralPath $StatePath -ErrorAction Stop
if ($stateItem.Length -gt 262144) { throw 'State is oversized' }
$bootstrapState = Get-Content -LiteralPath $StatePath -Raw | ConvertFrom-Json
$bootstrapHash = {
    param([string]$Path)
    $stream = [IO.File]::OpenRead($Path)
    try {
        $sha = [Security.Cryptography.SHA256]::Create()
        try { return ([BitConverter]::ToString($sha.ComputeHash($stream))).Replace('-','') }
        finally { $sha.Dispose() }
    } finally { $stream.Dispose() }
}
$common = [string]$manifest.commonScript
if ((& $bootstrapHash $ManifestPath) -cne ([string]$bootstrapState.manifestSha256).ToUpperInvariant()) { throw 'Deadman manifest-copy seal mismatch' }
if ((& $bootstrapHash $common) -cne ([string]$manifest.sealed.commonScriptSha256).ToUpperInvariant()) { throw 'Deadman common bootstrap seal mismatch' }
if ((& $bootstrapHash $PSCommandPath) -cne ([string]$manifest.sealed.deadmanScriptSha256).ToUpperInvariant()) { throw 'Deadman self bootstrap seal mismatch' }
. $common

Assert-P1Manifest $manifest
Assert-P1 ((Get-P1Sha256 $common) -ceq ([string]$manifest.sealed.commonScriptSha256).ToUpperInvariant()) 'Deadman common-script seal mismatch'
Assert-P1 ((Get-P1Sha256 $PSCommandPath) -ceq ([string]$manifest.sealed.deadmanScriptSha256).ToUpperInvariant()) 'Deadman self-seal mismatch'

$mutex = [Threading.Mutex]::OpenExisting($MutexName)
$completion = [Threading.EventWaitHandle]::OpenExisting($CompletionEventName)
$receiptPath = Join-Path (Split-Path -Parent $StatePath) 'deadman-receipt.json'
$receipt = [ordered]@{
    schema = 'gapminer-p1-deadman-receipt-v1'
    runId = [string]$manifest.runId
    pid = $PID
    armedUtc = $null
    wakeUtc = $null
    wakeReason = $null
    resumed = $false
    threadEvidenceBefore = @()
    threadEvidenceAfter = @()
    waitReasonInconsistent = $false
    replayCleanupFailure = $null
    orphanReplayPid = $null
    recoveryStateFailure = $null
    failure = $null
    endedUtc = $null
}

function Get-DeadmanExpectedTarget {
    $matches = @($manifest.goldenProcesses | Where-Object { [int]$_.pid -eq [int]$manifest.suspendPid })
    Assert-P1 ($matches.Count -eq 1) 'Deadman target identity is missing'
    return $matches[0]
}

function Enter-DeadmanWakeMutex {
    try {
        Enter-P1Mutex $mutex 30000
        return
    } catch {
        $leaseState = Read-P1State $StatePath
        $afterArmed = [string]$leaseState.current -in @(
            'ARMED','SUSPEND_SUCCEEDED','TEST_STARTED','TEST_ENDED',
            'TIMEOUT','RESUME_CLAIMED')
        if (-not $afterArmed) { throw }
        $controllerExpected = [pscustomobject]@{
            path=[string]$leaseState.controllerPath
            creationUtc=[string]$leaseState.controllerCreationUtc
        }
        try {
            $controllerHandle = Open-P1ProcessHandle ([uint32]$leaseState.controllerPid) -Terminate
        } catch {
            # It may already have exited; the abandoned mutex is then the authority.
            $controllerHandle = [IntPtr]::Zero
        }
        if ($controllerHandle -ne [IntPtr]::Zero) {
            try {
                Assert-P1ProcessIdentityFromHandle $controllerHandle $controllerExpected 'deadman timed-out controller owner' | Out-Null
                Invoke-P1TerminateAndWait $controllerHandle
            } finally { Close-P1Handle $controllerHandle }
        }
        # Terminating the exact owner makes any later NtSuspend impossible.
        # AbandonedMutexException is accepted by Enter-P1Mutex as ownership.
        Enter-P1Mutex $mutex 30000
    }
}

try {
    # ARMED is the deadman's durable acknowledgement, serialized by the same mutex
    # later used by both resume claimants.
    Enter-P1Mutex $mutex
    try {
        $state = Read-P1State $StatePath
        Assert-P1 ([string]$state.current -eq 'INTENT') 'Deadman can arm only from INTENT'
        Assert-P1 ([string]$state.nonce -ceq $Nonce) 'Deadman nonce mismatch'
        $expected = Get-DeadmanExpectedTarget
        $handle = Open-P1ProcessHandle ([uint32]$manifest.suspendPid) -SuspendResume
        try { Assert-P1ProcessIdentityFromHandle $handle $expected 'deadman arm target' | Out-Null }
        finally { Close-P1Handle $handle }
        Assert-P1NotSuspended ([uint32]$manifest.suspendPid) 'deadman arm target' | Out-Null
        $selfHandle = Open-P1ProcessHandle ([uint32]$PID)
        try { $selfIdentity = Get-P1HandleIdentity $selfHandle }
        finally { Close-P1Handle $selfHandle }
        $armedAt = [DateTimeOffset]::UtcNow
        $leaseExpires = $armedAt.AddSeconds([int]$manifest.deadmanSeconds)
        Write-P1StateTransitionUnlocked $StatePath @('INTENT') 'ARMED' -RootData @{
            deadmanPid=$PID; deadmanPath=$selfIdentity.path
            deadmanCreationUtc=$selfIdentity.creationUtc
            deadmanLeaseExpiresUtc=$leaseExpires.ToString('o')
        } -Data @{ deadmanPid=$PID; nonceSha256=([BitConverter]::ToString([Security.Cryptography.SHA256]::Create().ComputeHash([Text.Encoding]::UTF8.GetBytes($Nonce))).Replace('-','')) } | Out-Null
        $receipt.armedUtc = $armedAt.ToString('o')
    } finally { $mutex.ReleaseMutex() }

    $completed = $completion.WaitOne([int]$manifest.deadmanSeconds * 1000)
    $receipt.wakeUtc = [DateTimeOffset]::UtcNow.ToString('o')
    $receipt.wakeReason = if ($completed) { 'completion-event' } else { '210-second-deadman-timeout' }

    Enter-DeadmanWakeMutex
    try {
        $state = Read-P1State $StatePath
        Assert-P1 ([string]$state.nonce -ceq $Nonce) 'Deadman wake nonce mismatch'
        $terminalState = [string]$state.current -in @('RESUMED','DEADMAN_RESUMED','ABORTED_NO_SUSPEND','INTENT')
        if (-not $terminalState) {
            Assert-P1 ([string]$state.current -in @('ARMED','SUSPEND_SUCCEEDED','TEST_STARTED','TEST_ENDED','TIMEOUT','RESUME_CLAIMED')) "Deadman encountered unknown state $($state.current)"
        }

        try {
          # At the 210-second timeout, terminate only the controller-recorded,
          # handle-revalidated replay child. Golden identities are never killed.
          if ($null -eq $state.replayPid -and
              $null -ne $state.PSObject.Properties['replayLaunchIntentUtc']) {
              $intentUtc = [DateTimeOffset]::Parse([string]$state.replayLaunchIntentUtc)
              $expectedReplayPath = [IO.Path]::GetFullPath([string]$state.replayExpectedPath)
              $children = @(Get-CimInstance Win32_Process -Filter ("ParentProcessId = {0}" -f [int]$state.replayControllerPid) |
                  Where-Object {
                      -not [string]::IsNullOrWhiteSpace([string]$_.ExecutablePath) -and
                      [string]::Equals([IO.Path]::GetFullPath([string]$_.ExecutablePath), $expectedReplayPath, [StringComparison]::OrdinalIgnoreCase)
                  })
              Assert-P1 ($children.Count -le 1) 'Ambiguous suspended orphan replay children'
              if ($children.Count -eq 1) {
                  $orphanPid = [int]$children[0].ProcessId
                  $goldenIds = @($manifest.goldenProcesses | ForEach-Object { [int]$_.pid })
                  Assert-P1 (-not ($goldenIds -contains $orphanPid)) 'Deadman orphan discovery matched a golden PID'
                  $orphanHandle = Open-P1ProcessHandle ([uint32]$orphanPid) -Terminate
                  try {
                      $orphanIdentity = Get-P1HandleIdentity $orphanHandle
                      Assert-P1 ([string]::Equals($orphanIdentity.path, $expectedReplayPath, [StringComparison]::OrdinalIgnoreCase)) 'Orphan replay HANDLE path mismatch'
                      Assert-P1 ([DateTimeOffset]::Parse($orphanIdentity.creationUtc) -ge $intentUtc) 'Orphan replay predates launch intent'
                      Invoke-P1TerminateAndWait $orphanHandle
                  } finally { Close-P1Handle $orphanHandle }
                  $receipt.orphanReplayPid = $orphanPid
              }
          }
          if (-not $completed -and $null -ne $state.replayPid -and [int]$state.replayPid -gt 0) {
            $replayPid = [int]$state.replayPid
            $goldenIds = @($manifest.goldenProcesses | ForEach-Object { [int]$_.pid })
            Assert-P1 (-not ($goldenIds -contains $replayPid)) 'Deadman refuses to terminate a golden PID'
            $testStart = @($state.transitions | Where-Object { [string]$_.to -eq 'TEST_STARTED' } | Select-Object -Last 1)
            Assert-P1 ($testStart.Count -eq 1) 'Recorded replay PID lacks TEST_STARTED identity'
            try { $replayHandle = Open-P1ProcessHandle ([uint32]$replayPid) -Terminate } catch { $replayHandle = [IntPtr]::Zero }
            if ($replayHandle -ne [IntPtr]::Zero) {
                try {
                    $actualReplay = Get-P1HandleIdentity $replayHandle
                    Assert-P1 ([string]::Equals($actualReplay.path, [string]$manifest.sealed.replayExe.path, [StringComparison]::OrdinalIgnoreCase)) 'Deadman replay path mismatch'
                    Assert-P1 ([string]::Equals($actualReplay.path, [string]$testStart[0].data.replayPath, [StringComparison]::OrdinalIgnoreCase)) 'Deadman replay recorded path mismatch'
                    Assert-P1 ([DateTimeOffset]::Parse($actualReplay.creationUtc).UtcDateTime.Ticks -eq [DateTimeOffset]::Parse([string]$testStart[0].data.replayCreationUtc).UtcDateTime.Ticks) 'Deadman replay creation identity mismatch'
                    Invoke-P1TerminateAndWait $replayHandle
                } finally { Close-P1Handle $replayHandle }
            }
          }
          if (-not $completed -and [string]$state.current -eq 'TEST_STARTED') {
            Write-P1StateTransitionUnlocked $StatePath @('TEST_STARTED') 'TIMEOUT' @{
                replayPid=[int]$state.replayPid; seconds=[int]$manifest.deadmanSeconds; claimant='deadman'
            } | Out-Null
              $state = Read-P1State $StatePath
          }
        } catch {
            $receipt.replayCleanupFailure = [string]$_.Exception.Message
        } finally {
          # Golden recovery is physically unconditional: no replay cleanup,
          # receipt, or state-audit failure above may bypass this block.
          try { $state = Read-P1State $StatePath }
          catch { $receipt.recoveryStateFailure = [string]$_.Exception.Message; $state = $null }
          $stateCurrent = if ($null -eq $state) { '<unreadable>' } else { [string]$state.current }
          $expected = Get-DeadmanExpectedTarget
        $handle = Open-P1ProcessHandle ([uint32]$manifest.suspendPid) -SuspendResume
        try {
            Assert-P1ProcessIdentityFromHandle $handle $expected 'deadman resume target' | Out-Null
            $receipt.threadEvidenceBefore = @(Get-P1ThreadEvidence ([uint32]$manifest.suspendPid))
            $positive = @($receipt.threadEvidenceBefore | Where-Object { $_.suspendCount -gt 0 })
            $waitSuspended = @($receipt.threadEvidenceBefore | Where-Object { $_.waitReason -eq 'Suspended' })
            if ($positive.Count -eq 0) {
                # Another claimant already resumed it. Never decrement suspension counts blindly.
                if ($stateCurrent -eq 'ARMED') {
                    Write-P1StateTransitionUnlocked $StatePath @('ARMED') 'ABORTED_NO_SUSPEND' @{ claimant='deadman'; wakeReason=$receipt.wakeReason } | Out-Null
                    [void]$completion.Set()
                } elseif ($stateCurrent -eq 'RESUME_CLAIMED') {
                    Write-P1StateTransitionUnlocked $StatePath @('RESUME_CLAIMED') 'DEADMAN_RESUMED' @{ claimant='deadman'; observedAlreadyRunning=$true } | Out-Null
                    [void]$completion.Set()
                }
            } else {
            if ($waitSuspended.Count -eq 0) {
                $receipt.waitReasonInconsistent = $true
            }
            # ARMED cannot prove that suspension did not happen: the controller
            # can die after NtSuspendProcess and before its disk transition.
            if ($stateCurrent -eq 'ARMED') {
                try {
                    Write-P1StateTransitionUnlocked $StatePath @('ARMED') 'SUSPEND_SUCCEEDED' @{ recoveredPhysicalCrashWindow=$true; positiveSuspendThreadCount=$positive.Count } | Out-Null
                    $stateCurrent = 'SUSPEND_SUCCEEDED'
                } catch { $receipt.recoveryStateFailure = [string]$_.Exception.Message }
            }
            if ($stateCurrent -ne 'RESUME_CLAIMED' -and $stateCurrent -in @('SUSPEND_SUCCEEDED','TEST_STARTED','TEST_ENDED','TIMEOUT')) {
                try {
                    Write-P1StateTransitionUnlocked $StatePath @('SUSPEND_SUCCEEDED','TEST_STARTED','TEST_ENDED','TIMEOUT') 'RESUME_CLAIMED' @{ claimant='deadman'; wakeReason=$receipt.wakeReason } | Out-Null
                    $stateCurrent = 'RESUME_CLAIMED'
                } catch { $receipt.recoveryStateFailure = [string]$_.Exception.Message }
            }
            Invoke-P1NtResume $handle
            Assert-P1ProcessIdentityFromHandle $handle $expected 'deadman post-resume target' | Out-Null
            }
        } finally { Close-P1Handle $handle }
        if ($positive.Count -gt 0) {
            $receipt.threadEvidenceAfter = @(Assert-P1NotSuspended ([uint32]$manifest.suspendPid) 'deadman post-resume target')
            if ($stateCurrent -eq 'RESUME_CLAIMED') {
                try { Write-P1StateTransitionUnlocked $StatePath @('RESUME_CLAIMED') 'DEADMAN_RESUMED' @{ claimant='deadman'; wakeReason=$receipt.wakeReason } | Out-Null }
                catch { $receipt.recoveryStateFailure = [string]$_.Exception.Message }
            }
            $receipt.resumed = $true
            [void]$completion.Set()
        }
        }
    } finally { $mutex.ReleaseMutex() }
} catch {
    $receipt.failure = [string]$_.Exception.Message
    throw
} finally {
    $receipt.endedUtc = [DateTimeOffset]::UtcNow.ToString('o')
    try { Write-P1JsonAtomic $receiptPath $receipt } catch {}
    $completion.Dispose()
    $mutex.Dispose()
}
