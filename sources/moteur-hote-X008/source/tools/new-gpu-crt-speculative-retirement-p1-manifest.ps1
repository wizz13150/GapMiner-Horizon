[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$OutputPath,
    [Parameter(Mandatory)][string]$RunId,
    [Parameter(Mandatory)][string]$RunRoot,
    [Parameter(Mandatory)][string]$GpuUuid,

    [int]$SuspendPid = 21264,
    [Parameter(Mandatory)][string]$SuspendPath,
    [Parameter(Mandatory)][string]$SuspendCreationUtc,
    [int]$ParentPid = 18356,
    [Parameter(Mandatory)][string]$ParentPath,
    [Parameter(Mandatory)][string]$ParentCreationUtc,
    [int]$UiPid = 17712,
    [Parameter(Mandatory)][string]$UiPath,
    [Parameter(Mandatory)][string]$UiCreationUtc,

    [Parameter(Mandatory)][string]$ReplayExe,
    [Parameter(Mandatory)][ValidatePattern('^[0-9A-Fa-f]{64}$')][string]$ReplayExeSha256,
    [Parameter(Mandatory)][string]$GmpDll,
    [Parameter(Mandatory)][ValidatePattern('^[0-9A-Fa-f]{64}$')][string]$GmpDllSha256,
    [Parameter(Mandatory)][string]$CrtFile,
    [Parameter(Mandatory)][ValidatePattern('^[0-9A-Fa-f]{64}$')][string]$CrtFileSha256,
    [string]$PariDll = '',
    [string]$PariDllSha256 = '',

    [string]$NvidiaSmiPath = "$env:ProgramFiles\NVIDIA Corporation\NVSMI\nvidia-smi.exe",
    [ValidateRange(0,5)][int]$MaxGpuUtilizationWhileSuspended = 5,
    [ValidateRange(1,100)][int]$MinGpuUtilizationAfterResume = 10,
    [ValidateRange(1,10)][int]$GpuSampleIntervalSeconds = 2,
    [uint64]$Origin = 2440,
    [ValidatePattern('^[0-9A-Fa-f]{64}$')][string]$HashHex = 'e2f1bc39b61c1d478032638fd0e19bc6b3b81997453ca22de4c2c259892264df'
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$common = Join-Path $PSScriptRoot 'gpu-crt-speculative-retirement-p1-control-common.ps1'
$controller = Join-Path $PSScriptRoot 'invoke-gpu-crt-speculative-retirement-p1.ps1'
$deadman = Join-Path $PSScriptRoot 'watch-gpu-crt-speculative-retirement-p1-deadman.ps1'
. $common

Assert-P1 (-not (Test-Path -LiteralPath $OutputPath)) "Manifest output already exists: $OutputPath"
Assert-P1 (-not (Test-Path -LiteralPath $RunRoot)) "Run directory must be fresh: $RunRoot"
Assert-P1 ($SuspendPid -ne $ParentPid -and $SuspendPid -ne $UiPid -and $ParentPid -ne $UiPid) 'Golden PIDs must be distinct'
if (-not [string]::IsNullOrWhiteSpace($PariDll)) {
    Assert-P1 ($PariDllSha256 -match '^[0-9A-Fa-f]{64}$') 'PARI hash is required with PARI DLL'
}

$manifest = [ordered]@{
    schema = 'gapminer-p1-offline-replay-control-v1'
    runId = $RunId
    runRoot = [IO.Path]::GetFullPath($RunRoot)
    commonScript = [IO.Path]::GetFullPath($common)
    deadmanScript = [IO.Path]::GetFullPath($deadman)
    nvidiaSmiPath = [IO.Path]::GetFullPath($NvidiaSmiPath)
    timeoutSeconds = 180
    deadmanSeconds = 210
    suspendPid = $SuspendPid
    goldenProcesses = @(
        [ordered]@{ role='gpu0-compute'; pid=$SuspendPid; path=[IO.Path]::GetFullPath($SuspendPath); creationUtc=([DateTimeOffset]::Parse($SuspendCreationUtc).ToUniversalTime().ToString('o')) },
        [ordered]@{ role='launcher-parent'; pid=$ParentPid; path=[IO.Path]::GetFullPath($ParentPath); creationUtc=([DateTimeOffset]::Parse($ParentCreationUtc).ToUniversalTime().ToString('o')) },
        [ordered]@{ role='horizon-ui'; pid=$UiPid; path=[IO.Path]::GetFullPath($UiPath); creationUtc=([DateTimeOffset]::Parse($UiCreationUtc).ToUniversalTime().ToString('o')) }
    )
    gpu = [ordered]@{
        index = 0
        uuid = $GpuUuid
        allowedComputePidsWhileSuspended = @($SuspendPid)
        maxUtilizationWhileSuspended = $MaxGpuUtilizationWhileSuspended
        minUtilizationAfterResume = $MinGpuUtilizationAfterResume
        sampleIntervalSeconds = $GpuSampleIntervalSeconds
    }
    replay = [ordered]@{
        device = 0; rows = 32; waveWidth = 4; sievePrimes = 1000000
        origin = $Origin; hashHex = $HashHex.ToLowerInvariant()
    }
    sealed = [ordered]@{
        replayExe = [ordered]@{ path=[IO.Path]::GetFullPath($ReplayExe); sha256=$ReplayExeSha256.ToUpperInvariant() }
        gmpDll = [ordered]@{ path=[IO.Path]::GetFullPath($GmpDll); sha256=$GmpDllSha256.ToUpperInvariant() }
        crtFile = [ordered]@{ path=[IO.Path]::GetFullPath($CrtFile); sha256=$CrtFileSha256.ToUpperInvariant() }
        pariDll = if ([string]::IsNullOrWhiteSpace($PariDll)) { $null } else { [ordered]@{ path=[IO.Path]::GetFullPath($PariDll); sha256=$PariDllSha256.ToUpperInvariant() } }
        controllerScriptSha256 = Get-P1Sha256 $controller
        commonScriptSha256 = Get-P1Sha256 $common
        deadmanScriptSha256 = Get-P1Sha256 $deadman
    }
}

Write-P1JsonAtomic $OutputPath $manifest
$loaded = Read-P1Json $OutputPath 262144
Assert-P1Manifest $loaded
[pscustomobject]@{
    manifest = [IO.Path]::GetFullPath($OutputPath)
    sha256 = Get-P1Sha256 $OutputPath
    runId = $RunId
    runRoot = [IO.Path]::GetFullPath($RunRoot)
}
