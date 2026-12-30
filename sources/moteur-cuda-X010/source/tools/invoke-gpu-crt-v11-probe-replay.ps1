[CmdletBinding(DefaultParameterSetName = 'Golden')]
param(
    [Parameter(ParameterSetName = 'Golden')]
    [switch]$Golden,

    [Parameter(ParameterSetName = 'Oracle', Mandatory = $true)]
    [switch]$Oracle,

    [Parameter(ParameterSetName = 'Dll', Mandatory = $true)]
    [string]$CudaDll,

    [Parameter(ParameterSetName = 'Dll')]
    [string]$CudaDllSha256 = '041A74B1D503D39CDA916C58CC1FC31000C87C18BE94EF0DC7106ADC35A62C0D',

    [Parameter(ParameterSetName = 'Dll')]
    [string]$GpuUuid,

    [string]$Receipt
)

$ErrorActionPreference = 'Stop'
$repo = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
$frontier = 'C:\Gapcoin\Gapcoin-Frontier\research\fsgs-g0\frontier-highbit-segmented-v1'
$exe = Join-Path $repo 'build\gpu-crt-v11-probe-replay-v1\gpu-crt-v11-probe-replay.exe'
$pari = 'C:\Gapcoin\run\pari-exact-runtime-v1\libpari.dll'
$field = 'C:\Gapcoin\qa-temp\minimum-merit-filter-positive-281-v2\minimum-merit-positive-281.p4field.bin'
$composite = 'C:\Gapcoin\qa-temp\minimum-merit-filter-positive-281-v2\minimum-merit-positive-281.composite.bin'

$pins = @(
    @{ Path = (Join-Path $frontier 'm19_adaptive_prime_net.h'); Sha256 = 'B3B24A48B8E6BFBD119E860835B97FBE9097963E98245D9CC9838FEAFEE30F51' },
    @{ Path = (Join-Path $frontier 'm19_multi_net_scheduler.h'); Sha256 = '77CEA3FFAB2090210BE18BA8D93A8A695F1CA04332EF06D9F50EA8A07084B071' },
    @{ Path = (Join-Path $frontier 'pari_exact_runtime.h'); Sha256 = '31DEE70B0F66B2CD38845013F5B5C40EFB16FE2C87F95E401128F20E7EBFCDD2' },
    @{ Path = (Join-Path $repo 'src\MinimumMeritFilter.h'); Sha256 = 'E4CDC53F966C800D3404EDC760B7C35F5D56FDACE9C469ECEEFB4BDCB090ECAE' },
    @{ Path = (Join-Path $repo 'tools\gpu-crt-canonical-cuda-replay.cpp'); Sha256 = '2324E87B7D9B4F786CF72EA3AC9CE2D0E730480ADE9AB1D322185D8C821D4BEC' },
    @{ Path = (Join-Path $repo 'src\gpu\plugin\v2\gapminer_gpu_executor_abi_v2.h'); Sha256 = 'A031E33202E223C4085EE2AEA10E3C6BB919C2BAEF3F43A4A702E7B570531FBD' },
    @{ Path = (Join-Path $repo 'src\gpu\plugin\v2\GpuJobBuilder.cpp'); Sha256 = 'B87F6B08C2E04FB8315DAF3E84FA4A88B4BA4A302BB4768F38E70E8FAAB817CA' },
    @{ Path = (Join-Path $repo 'src\gpu\plugin\v2\GpuExecutorLoader.cpp'); Sha256 = 'DA0FF5997A868E4BEB1D5490C2A036347E4F95FCDD5AB3A8C4AFAE088159B55C' },
    @{ Path = (Join-Path $repo 'tools\gpu-crt-v11-probe-replay.cpp'); Sha256 = '56878E3EB395F5BE6FE110C419AD4EEDD567C79EAE3E7215D1C51F7543B348C6' },
    @{ Path = $exe; Sha256 = 'CC8138851CBBA47BCEDE91C8FEB2B0AFD24ED928D37D1B3B407E1E111A5D24B2' },
    @{ Path = (Join-Path (Split-Path -Parent $exe) 'libgmp-10.dll'); Sha256 = 'C2567CCF3F410C3411BA7CD4B7BA14F393A0E70A1D0C0593297DF6706B5FBA96' },
    @{ Path = $pari; Sha256 = '0A225B56851FE2DB6FFEC4E4553C666548960409C21318DD8F45069C8BEBF606' }
)
foreach ($pin in $pins) {
    if (-not (Test-Path -LiteralPath $pin.Path -PathType Leaf)) {
        throw "Pinned input is missing: $($pin.Path)"
    }
    $actual = (Get-FileHash -Algorithm SHA256 -LiteralPath $pin.Path).Hash
    if ($actual -ne $pin.Sha256) {
        throw "Pinned input changed: $($pin.Path) expected=$($pin.Sha256) actual=$actual"
    }
}
if (-not (Test-Path -LiteralPath $exe -PathType Leaf)) {
    throw "Build the harness first with tools\build-gpu-crt-v11-probe-replay.cmd"
}

if ([string]::IsNullOrWhiteSpace($Receipt)) {
    $stamp = [DateTime]::UtcNow.ToString('yyyyMMddTHHmmssfffZ')
    $Receipt = Join-Path $repo "build\gpu-crt-v11-probe-replay-v1\receipt-$stamp.jsonl"
}
if (Test-Path -LiteralPath $Receipt) {
    throw "Receipt is create-only and already exists: $Receipt"
}

if ($PSCmdlet.ParameterSetName -eq 'Oracle') {
    & $exe oracle $Receipt
    exit $LASTEXITCODE
}

if ($PSCmdlet.ParameterSetName -eq 'Golden') {
    & $exe golden $field $composite $pari $Receipt
    exit $LASTEXITCODE
}

if (-not (Test-Path -LiteralPath $CudaDll -PathType Leaf)) {
    throw "CUDA DLL is missing: $CudaDll"
}
$actualDllHash = (Get-FileHash -Algorithm SHA256 -LiteralPath $CudaDll).Hash
if ($actualDllHash -ne $CudaDllSha256) {
    throw "CUDA DLL hash mismatch: expected=$CudaDllSha256 actual=$actualDllHash"
}
if (-not [string]::IsNullOrWhiteSpace($GpuUuid)) {
    $env:CUDA_VISIBLE_DEVICES = $GpuUuid
}
& $exe dll $CudaDll $CudaDllSha256 $pari $Receipt
exit $LASTEXITCODE
