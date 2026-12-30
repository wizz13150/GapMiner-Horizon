Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

if (-not ('GapMinerP1.Native' -as [type])) {
    Add-Type -TypeDefinition @'
using System;
using System.Runtime.InteropServices;
using System.Text;

namespace GapMinerP1 {
    [StructLayout(LayoutKind.Sequential, CharSet=CharSet.Unicode)]
    public struct STARTUPINFO {
        public Int32 cb;
        public string lpReserved;
        public string lpDesktop;
        public string lpTitle;
        public Int32 dwX;
        public Int32 dwY;
        public Int32 dwXSize;
        public Int32 dwYSize;
        public Int32 dwXCountChars;
        public Int32 dwYCountChars;
        public Int32 dwFillAttribute;
        public Int32 dwFlags;
        public Int16 wShowWindow;
        public Int16 cbReserved2;
        public IntPtr lpReserved2;
        public IntPtr hStdInput;
        public IntPtr hStdOutput;
        public IntPtr hStdError;
    }

    [StructLayout(LayoutKind.Sequential)]
    public struct PROCESS_INFORMATION {
        public IntPtr hProcess;
        public IntPtr hThread;
        public UInt32 dwProcessId;
        public UInt32 dwThreadId;
    }

    public static class Native {
        [DllImport("kernel32.dll", SetLastError=true)]
        public static extern IntPtr OpenProcess(uint access, bool inherit, uint pid);

        [DllImport("kernel32.dll", SetLastError=true)]
        [return: MarshalAs(UnmanagedType.Bool)]
        public static extern bool CloseHandle(IntPtr handle);

        [DllImport("kernel32.dll", SetLastError=true, CharSet=CharSet.Unicode)]
        [return: MarshalAs(UnmanagedType.Bool)]
        public static extern bool QueryFullProcessImageName(
            IntPtr process, uint flags, StringBuilder path, ref uint size);

        [DllImport("kernel32.dll", SetLastError=true)]
        [return: MarshalAs(UnmanagedType.Bool)]
        public static extern bool GetProcessTimes(
            IntPtr process, out long creation, out long exit,
            out long kernel, out long user);

        [DllImport("kernel32.dll", SetLastError=true)]
        public static extern IntPtr OpenThread(uint access, bool inherit, uint tid);

        [DllImport("kernel32.dll", SetLastError=true, CharSet=CharSet.Unicode)]
        [return: MarshalAs(UnmanagedType.Bool)]
        public static extern bool CreateProcess(
            string applicationName, StringBuilder commandLine,
            IntPtr processAttributes, IntPtr threadAttributes,
            bool inheritHandles, UInt32 creationFlags, IntPtr environment,
            string currentDirectory, ref STARTUPINFO startupInfo,
            out PROCESS_INFORMATION processInformation);

        [DllImport("kernel32.dll", SetLastError=true)]
        public static extern UInt32 ResumeThread(IntPtr thread);

        [DllImport("kernel32.dll", SetLastError=true)]
        [return: MarshalAs(UnmanagedType.Bool)]
        public static extern bool TerminateProcess(IntPtr process, UInt32 exitCode);

        [DllImport("kernel32.dll", SetLastError=true)]
        public static extern UInt32 WaitForSingleObject(IntPtr handle, UInt32 milliseconds);

        [DllImport("kernel32.dll", SetLastError=true)]
        [return: MarshalAs(UnmanagedType.Bool)]
        public static extern bool SetHandleInformation(IntPtr handle, UInt32 mask, UInt32 flags);

        [DllImport("ntdll.dll")]
        public static extern int NtSuspendProcess(IntPtr process);

        [DllImport("ntdll.dll")]
        public static extern int NtResumeProcess(IntPtr process);

        [DllImport("ntdll.dll")]
        public static extern int NtQueryInformationThread(
            IntPtr thread, int informationClass, out UInt32 information,
            UInt32 informationLength, IntPtr returnLength);
    }
}
'@
}

$script:ProcessSuspendResume = [uint32]0x0800
$script:ProcessQueryLimitedInformation = [uint32]0x1000
$script:ProcessTerminate = [uint32]0x0001
$script:Synchronize = [uint32]0x00100000
$script:ThreadQueryLimitedInformation = [uint32]0x0800
$script:ThreadSuspendCountInformationClass = 35

function Assert-P1 {
    param([Parameter(Mandatory)][bool]$Condition,
          [Parameter(Mandatory)][string]$Message)
    if (-not $Condition) { throw $Message }
}

function Read-P1Json {
    param([Parameter(Mandatory)][string]$LiteralPath,
          [int64]$MaximumBytes = 262144)
    $item = Get-Item -LiteralPath $LiteralPath -ErrorAction Stop
    Assert-P1 ($item.Length -le $MaximumBytes) "Refusing oversized JSON: $LiteralPath ($($item.Length) bytes)"
    return (Get-Content -LiteralPath $LiteralPath -Raw -ErrorAction Stop | ConvertFrom-Json)
}

function Write-P1JsonAtomic {
    param([Parameter(Mandatory)][string]$LiteralPath,
          [Parameter(Mandatory)]$Value)
    $directory = Split-Path -Parent $LiteralPath
    [System.IO.Directory]::CreateDirectory($directory) | Out-Null
    $temporary = Join-Path $directory ('.' + [IO.Path]::GetFileName($LiteralPath) + '.' + [guid]::NewGuid().ToString('N') + '.tmp')
    $backup = Join-Path $directory ('.' + [IO.Path]::GetFileName($LiteralPath) + '.' + [guid]::NewGuid().ToString('N') + '.bak')
    try {
        $json = $Value | ConvertTo-Json -Depth 16
        [IO.File]::WriteAllText($temporary, $json + [Environment]::NewLine,
            [Text.UTF8Encoding]::new($false))
        if ([IO.File]::Exists($LiteralPath)) {
            # Windows PowerShell/.NET Framework rejects a null backup path for
            # this overload.  A same-directory backup preserves the atomic
            # replacement contract and is removed only after Replace returns.
            [IO.File]::Replace($temporary, $LiteralPath, $backup, $true)
        } else {
            [IO.File]::Move($temporary, $LiteralPath)
        }
    } finally {
        foreach ($cleanupPath in @($temporary, $backup)) {
            try {
                if (Test-Path -LiteralPath $cleanupPath) {
                    Remove-Item -LiteralPath $cleanupPath -Force -ErrorAction Stop
                }
            } catch {
                # The target was already published atomically (or deliberately
                # left untouched).  Cleanup must not rewrite that outcome.
            }
        }
    }
}

function Get-P1Sha256 {
    param([Parameter(Mandatory)][string]$LiteralPath)
    return (Get-FileHash -LiteralPath $LiteralPath -Algorithm SHA256 -ErrorAction Stop).Hash.ToUpperInvariant()
}

function Assert-P1SealedFile {
    param([Parameter(Mandatory)]$Seal,
          [Parameter(Mandatory)][string]$Label)
    $path = [string]$Seal.path
    $hash = [string]$Seal.sha256
    Assert-P1 ([IO.Path]::IsPathRooted($path)) "$Label path must be absolute"
    Assert-P1 (Test-Path -LiteralPath $path -PathType Leaf) "$Label missing: $path"
    Assert-P1 ($hash -match '^[0-9A-Fa-f]{64}$') "$Label SHA256 is invalid"
    Assert-P1 ((Get-P1Sha256 $path) -ceq $hash.ToUpperInvariant()) "$Label SHA256 mismatch: $path"
}

function Open-P1ProcessHandle {
    param([Parameter(Mandatory)][uint32]$ProcessId,
          [switch]$SuspendResume,
          [switch]$Terminate)
    $access = $script:ProcessQueryLimitedInformation
    if ($SuspendResume) { $access = $access -bor $script:ProcessSuspendResume }
    if ($Terminate) { $access = $access -bor $script:ProcessTerminate -bor $script:Synchronize }
    $handle = [GapMinerP1.Native]::OpenProcess($access, $false, $ProcessId)
    if ($handle -eq [IntPtr]::Zero) {
        throw "OpenProcess($ProcessId) failed: $([Runtime.InteropServices.Marshal]::GetLastWin32Error())"
    }
    return $handle
}

function Close-P1Handle {
    param([Parameter(Mandatory)][IntPtr]$Handle)
    if ($Handle -ne [IntPtr]::Zero -and -not [GapMinerP1.Native]::CloseHandle($Handle)) {
        throw "CloseHandle failed: $([Runtime.InteropServices.Marshal]::GetLastWin32Error())"
    }
}

function Get-P1HandleIdentity {
    param([Parameter(Mandatory)][IntPtr]$Handle)
    $capacity = [uint32]32768
    $builder = [Text.StringBuilder]::new([int]$capacity)
    if (-not [GapMinerP1.Native]::QueryFullProcessImageName($Handle, 0, $builder, [ref]$capacity)) {
        throw "QueryFullProcessImageName failed: $([Runtime.InteropServices.Marshal]::GetLastWin32Error())"
    }
    [long]$creation = 0; [long]$exit = 0; [long]$kernel = 0; [long]$user = 0
    if (-not [GapMinerP1.Native]::GetProcessTimes($Handle, [ref]$creation, [ref]$exit, [ref]$kernel, [ref]$user)) {
        throw "GetProcessTimes failed: $([Runtime.InteropServices.Marshal]::GetLastWin32Error())"
    }
    [pscustomobject]@{
        path = [IO.Path]::GetFullPath($builder.ToString())
        creationUtc = [DateTime]::FromFileTimeUtc($creation).ToString('o')
    }
}

function Assert-P1ProcessIdentityFromHandle {
    param([Parameter(Mandatory)][IntPtr]$Handle,
          [Parameter(Mandatory)]$Expected,
          [Parameter(Mandatory)][string]$Label)
    $actual = Get-P1HandleIdentity $Handle
    $expectedPath = [IO.Path]::GetFullPath([string]$Expected.path)
    Assert-P1 ([string]::Equals($actual.path, $expectedPath, [StringComparison]::OrdinalIgnoreCase)) "$Label path identity mismatch"
    $expectedTime = [DateTimeOffset]::Parse([string]$Expected.creationUtc).UtcDateTime
    $actualTime = [DateTimeOffset]::Parse([string]$actual.creationUtc).UtcDateTime
    Assert-P1 ($actualTime.Ticks -eq $expectedTime.Ticks) "$Label creation-time identity mismatch"
    return $actual
}

function Get-P1ThreadEvidence {
    param([Parameter(Mandatory)][uint32]$ProcessId)
    $process = Get-Process -Id $ProcessId -ErrorAction Stop
    $rows = @()
    foreach ($thread in @($process.Threads)) {
        $threadHandle = [GapMinerP1.Native]::OpenThread($script:ThreadQueryLimitedInformation, $false, [uint32]$thread.Id)
        if ($threadHandle -eq [IntPtr]::Zero) {
            throw "OpenThread($($thread.Id)) failed: $([Runtime.InteropServices.Marshal]::GetLastWin32Error())"
        }
        try {
            [uint32]$suspendCount = 0
            $status = [GapMinerP1.Native]::NtQueryInformationThread(
                $threadHandle, $script:ThreadSuspendCountInformationClass,
                [ref]$suspendCount, 4, [IntPtr]::Zero)
            Assert-P1 ($status -eq 0) ("NtQueryInformationThread(ThreadSuspendCount) failed for TID {0}: NTSTATUS 0x{1:X8}" -f $thread.Id, [uint32]$status)
            $state = [string]$thread.ThreadState
            $reason = ''
            if ($state -eq 'Wait') {
                try { $reason = [string]$thread.WaitReason } catch { $reason = '<unavailable>' }
            }
            $rows += [pscustomobject]@{
                tid = [uint32]$thread.Id
                state = $state
                waitReason = $reason
                suspendCount = $suspendCount
            }
        } finally {
            Close-P1Handle $threadHandle
        }
    }
    Assert-P1 ($rows.Count -gt 0) "PID $ProcessId has no live threads"
    return @($rows)
}

function Assert-P1NotSuspended {
    param([Parameter(Mandatory)][uint32]$ProcessId,
          [Parameter(Mandatory)][string]$Label)
    $threads = @(Get-P1ThreadEvidence $ProcessId)
    Assert-P1 (-not ($threads | Where-Object { $_.suspendCount -gt 0 -or $_.waitReason -eq 'Suspended' })) "$Label already contains suspended threads"
    return $threads
}

function Assert-P1Suspended {
    param([Parameter(Mandatory)][uint32]$ProcessId,
          [Parameter(Mandatory)][string]$Label)
    $threads = @(Get-P1ThreadEvidence $ProcessId)
    Assert-P1 ([bool]($threads | Where-Object { $_.suspendCount -gt 0 })) "$Label has no positive ThreadSuspendCount"
    Assert-P1 ([bool]($threads | Where-Object { $_.waitReason -eq 'Suspended' })) "$Label has no WaitReason Suspended thread"
    return $threads
}

function Invoke-P1NtSuspend {
    param([Parameter(Mandatory)][IntPtr]$Handle)
    $status = [GapMinerP1.Native]::NtSuspendProcess($Handle)
    Assert-P1 ($status -eq 0) ("NtSuspendProcess failed: NTSTATUS 0x{0:X8}" -f [uint32]$status)
}

function Invoke-P1NtResume {
    param([Parameter(Mandatory)][IntPtr]$Handle)
    $status = [GapMinerP1.Native]::NtResumeProcess($Handle)
    Assert-P1 ($status -eq 0) ("NtResumeProcess failed: NTSTATUS 0x{0:X8}" -f [uint32]$status)
}

function Invoke-P1TerminateAndWait {
    param([Parameter(Mandatory)][IntPtr]$Handle,
          [uint32]$ExitCode = 57005,
          [uint32]$TimeoutMilliseconds = 10000)
    $wait = [GapMinerP1.Native]::WaitForSingleObject($Handle, 0)
    if ($wait -eq [uint32]0) { return }
    Assert-P1 ($wait -eq [uint32]0x102) ("Unexpected pre-terminate wait result 0x{0:X8}" -f $wait)
    Assert-P1 ([GapMinerP1.Native]::TerminateProcess($Handle, $ExitCode)) "TerminateProcess failed: $([Runtime.InteropServices.Marshal]::GetLastWin32Error())"
    $wait = [GapMinerP1.Native]::WaitForSingleObject($Handle, $TimeoutMilliseconds)
    Assert-P1 ($wait -eq [uint32]0) ("Process did not terminate, wait result 0x{0:X8}" -f $wait)
}

function Open-P1Mutex {
    param([Parameter(Mandatory)][string]$Name)
    return [Threading.Mutex]::new($false, $Name)
}

function Enter-P1Mutex {
    param([Parameter(Mandatory)][Threading.Mutex]$Mutex,
          [int]$TimeoutMilliseconds = 30000)
    try { $acquired = $Mutex.WaitOne($TimeoutMilliseconds) }
    catch [Threading.AbandonedMutexException] { $acquired = $true }
    Assert-P1 $acquired "Timed out acquiring control mutex"
}

function Read-P1State {
    param([Parameter(Mandatory)][string]$StatePath)
    return Read-P1Json $StatePath 262144
}

function Write-P1StateTransitionUnlocked {
    param([Parameter(Mandatory)][string]$StatePath,
          [Parameter(Mandatory)][string[]]$Expected,
          [Parameter(Mandatory)][string]$Next,
          [hashtable]$Data = @{},
          [hashtable]$RootData = @{})
    $state = Read-P1State $StatePath
    Assert-P1 ($Expected -contains [string]$state.current) "Illegal state transition $($state.current) -> $Next"
    $transition = [ordered]@{
        sequence = @($state.transitions).Count + 1
        from = [string]$state.current
        to = $Next
        utc = [DateTimeOffset]::UtcNow.ToString('o')
        writerPid = $PID
        data = $Data
    }
    $state.current = $Next
    foreach ($key in $RootData.Keys) {
        if ($null -ne $state.PSObject.Properties[$key]) { $state.$key = $RootData[$key] }
        else { $state | Add-Member -NotePropertyName $key -NotePropertyValue $RootData[$key] }
    }
    $state.transitions = @($state.transitions) + @([pscustomobject]$transition)
    Write-P1JsonAtomic $StatePath $state
    return $state
}

function Get-P1NvidiaSnapshot {
    param([Parameter(Mandatory)]$Manifest)
    $smi = [string]$Manifest.nvidiaSmiPath
    Assert-P1 (Test-Path -LiteralPath $smi -PathType Leaf) "nvidia-smi missing"
    $gpuLines = @(& $smi '--query-gpu=index,uuid,utilization.gpu' '--format=csv,noheader,nounits' 2>&1)
    Assert-P1 ($LASTEXITCODE -eq 0) "nvidia-smi GPU query failed"
    $gpu = $null
    foreach ($line in $gpuLines) {
        $parts = ([string]$line).Split(',') | ForEach-Object { $_.Trim() }
        if ($parts.Count -eq 3 -and [int]$parts[0] -eq [int]$Manifest.gpu.index) {
            $gpu = [pscustomobject]@{ index=[int]$parts[0]; uuid=$parts[1]; utilization=[int]$parts[2] }
        }
    }
    Assert-P1 ($null -ne $gpu) "Configured GPU was not reported"
    Assert-P1 ([string]::Equals([string]$gpu.uuid, [string]$Manifest.gpu.uuid, [StringComparison]::OrdinalIgnoreCase)) "GPU UUID mismatch"
    $computeLines = @(& $smi '--query-compute-apps=pid,gpu_uuid,process_name' '--format=csv,noheader,nounits' 2>&1)
    Assert-P1 ($LASTEXITCODE -eq 0) "nvidia-smi compute-app query failed"
    $compute = @()
    foreach ($line in $computeLines) {
        $parts = ([string]$line).Split(',') | ForEach-Object { $_.Trim() }
        if ($parts.Count -ge 3 -and $parts[0] -match '^\d+$' -and
            [string]::Equals($parts[1], [string]$Manifest.gpu.uuid, [StringComparison]::OrdinalIgnoreCase)) {
            $compute += [pscustomobject]@{ pid=[int]$parts[0]; uuid=$parts[1]; name=($parts[2..($parts.Count-1)] -join ',') }
        }
    }
    return [pscustomobject]@{ utc=[DateTimeOffset]::UtcNow.ToString('o'); gpu=$gpu; compute=@($compute) }
}

function Get-P1GpuSamples {
    param([Parameter(Mandatory)]$Manifest,
          [ValidateRange(1,10)][int]$Count = 3,
          [ValidateRange(0,30)][int]$IntervalSeconds = 2)
    $samples = @()
    for ($index = 0; $index -lt $Count; ++$index) {
        if ($index -gt 0) { Start-Sleep -Seconds $IntervalSeconds }
        $samples += Get-P1NvidiaSnapshot $Manifest
    }
    return @($samples)
}

function Wait-P1GpuQuiescent {
    param([Parameter(Mandatory)]$Manifest,
          [Parameter(Mandatory)]$BaselineSamples,
          [ValidateRange(2,10)][int]$MaximumSamples = 10)
    Assert-P1 (@($BaselineSamples).Count -eq 3) 'GPU settle requires exactly three baseline samples'
    Assert-P1 ([int]$Manifest.gpu.sampleIntervalSeconds -eq 1) 'GPU settle cadence must be exactly one second'

    $targetPid = [int]$Manifest.suspendPid
    $allowedPids = @($Manifest.gpu.allowedComputePidsWhileSuspended | ForEach-Object { [int]$_ })
    $baselineTuples = @{}
    foreach ($baseline in @($BaselineSamples)) {
        Assert-P1 (@($baseline.compute | Where-Object { [int]$_.pid -eq $targetPid }).Count -eq 1) 'Golden compute PID must appear exactly once in every baseline sample'
        foreach ($app in @($baseline.compute)) {
            $key = '{0}|{1}|{2}' -f [int]$app.pid, ([string]$app.uuid).ToUpperInvariant(), ([string]$app.name).ToLowerInvariant()
            $baselineTuples[$key] = $true
        }
    }

    $samples = @()
    $quietStreak = 0
    $clock = [Diagnostics.Stopwatch]::StartNew()
    for ($index = 0; $index -lt $MaximumSamples; ++$index) {
        if ($index -gt 0) { Start-Sleep -Seconds 1 }
        $sample = Get-P1NvidiaSnapshot $Manifest
        $sample | Add-Member -NotePropertyName settleElapsedMs -NotePropertyValue ([int64]$clock.ElapsedMilliseconds)
        $samples += $sample
        foreach ($app in @($sample.compute)) {
            $key = '{0}|{1}|{2}' -f [int]$app.pid, ([string]$app.uuid).ToUpperInvariant(), ([string]$app.name).ToLowerInvariant()
            Assert-P1 ($baselineTuples.ContainsKey($key) -or $allowedPids -contains [int]$app.pid) "New/unapproved GPU identity appeared: $key"
        }
        if ([int]$sample.gpu.utilization -le [int]$Manifest.gpu.maxUtilizationWhileSuspended) {
            ++$quietStreak
        } else {
            $quietStreak = 0
        }
        if ($quietStreak -ge 2) { return @($samples) }
    }
    throw "GPU did not reach two consecutive quiescent samples within $MaximumSamples seconds"
}

function Assert-P1GpuWorking {
    param([Parameter(Mandatory)]$Manifest,
          [Parameter(Mandatory)]$Samples)
    foreach ($sample in @($Samples)) {
        Assert-P1 ([int]$sample.gpu.utilization -ge [int]$Manifest.gpu.minUtilizationAfterResume) "GPU work sample below minimum"
        Assert-P1 ([bool](@($sample.compute) | Where-Object { [int]$_.pid -eq [int]$Manifest.suspendPid })) "Golden compute PID absent after resume"
    }
}

function Wait-P1GpuWorking {
    param([Parameter(Mandatory)]$Manifest,
          [ValidateRange(2,10)][int]$MaximumSamples = 10)
    $samples = @()
    $workingStreak = 0
    $clock = [Diagnostics.Stopwatch]::StartNew()
    for ($index = 0; $index -lt $MaximumSamples; ++$index) {
        if ($index -gt 0) { Start-Sleep -Seconds 1 }
        $sample = Get-P1NvidiaSnapshot $Manifest
        $sample | Add-Member -NotePropertyName resumeElapsedMs -NotePropertyValue ([int64]$clock.ElapsedMilliseconds)
        $samples += $sample
        $targetPresent = [bool](@($sample.compute) | Where-Object { [int]$_.pid -eq [int]$Manifest.suspendPid })
        if ($targetPresent -and [int]$sample.gpu.utilization -ge [int]$Manifest.gpu.minUtilizationAfterResume) {
            ++$workingStreak
        } else {
            $workingStreak = 0
        }
        if ($workingStreak -ge 2) { return @($samples) }
    }
    throw "Golden GPU did not reach two consecutive productive samples within $MaximumSamples seconds"
}

function Assert-P1Manifest {
    param([Parameter(Mandatory)]$Manifest)
    Assert-P1 ([string]$Manifest.schema -eq 'gapminer-p1-offline-replay-control-v1') "Manifest schema mismatch"
    Assert-P1 ([string]$Manifest.runId -match '^[A-Za-z0-9][A-Za-z0-9_.-]{7,80}$') "Invalid runId"
    Assert-P1 ([int]$Manifest.replay.device -eq 0) "Replay device must be 0"
    Assert-P1 ([int]$Manifest.replay.rows -eq 32) "Replay rows must be 32"
    Assert-P1 ([int]$Manifest.replay.waveWidth -eq 4) "Replay wave width must be 4"
    Assert-P1 ([int]$Manifest.replay.sievePrimes -eq 1000000) "Replay sieve-primes must be 1000000"
    Assert-P1 ([int]$Manifest.timeoutSeconds -eq 180) "Replay timeout must be 180 seconds"
    Assert-P1 ([int]$Manifest.deadmanSeconds -eq 210) "Deadman timeout must be 210 seconds"
    Assert-P1 ([string]$Manifest.sealed.controllerScriptSha256 -match '^[0-9A-Fa-f]{64}$') "Controller seal is invalid"
    Assert-P1 (@($Manifest.goldenProcesses).Count -eq 3) "Exactly three golden process identities are required"
    $ids = @($Manifest.goldenProcesses | ForEach-Object { [int]$_.pid })
    Assert-P1 (($ids | Select-Object -Unique).Count -eq 3) "Golden PIDs must be unique"
    Assert-P1 ($ids -contains [int]$Manifest.suspendPid) "suspendPid must be a golden PID"
    Assert-P1 (-not ($ids -contains 0)) "PID zero is forbidden"
    foreach ($identity in @($Manifest.goldenProcesses)) {
        Assert-P1 ([IO.Path]::IsPathRooted([string]$identity.path)) "Golden process path must be absolute"
        [void][DateTimeOffset]::Parse([string]$identity.creationUtc)
    }
    Assert-P1SealedFile $Manifest.sealed.replayExe 'replay EXE'
    Assert-P1SealedFile $Manifest.sealed.gmpDll 'GMP DLL'
    Assert-P1 ([string]::Equals(
        [IO.Path]::GetDirectoryName([IO.Path]::GetFullPath([string]$Manifest.sealed.replayExe.path)),
        [IO.Path]::GetDirectoryName([IO.Path]::GetFullPath([string]$Manifest.sealed.gmpDll.path)),
        [StringComparison]::OrdinalIgnoreCase)) 'Sealed GMP DLL must be adjacent to replay EXE'
    Assert-P1SealedFile $Manifest.sealed.crtFile 'CRT file'
    if ($null -ne $Manifest.sealed.pariDll -and -not [string]::IsNullOrWhiteSpace([string]$Manifest.sealed.pariDll.path)) {
        Assert-P1SealedFile $Manifest.sealed.pariDll 'PARI DLL'
    }
    Assert-P1 ([IO.Path]::IsPathRooted([string]$Manifest.runRoot)) "runRoot must be absolute"
    Assert-P1 ([IO.Path]::IsPathRooted([string]$Manifest.deadmanScript)) "deadmanScript must be absolute"
    Assert-P1 ([IO.Path]::IsPathRooted([string]$Manifest.commonScript)) "commonScript must be absolute"
}
