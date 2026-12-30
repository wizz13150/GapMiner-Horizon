param(
    [string]$SourceRoot = 'C:\Gapcoin\GapMiner-Unified',
    [string]$OutputDirectory = 'C:\Gapcoin\stage\E03C3-PERSISTENT-PRODUCTION-20260823',
    [string]$MingwRoot = 'C:\msys64\mingw64'
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest

$compiler = Join-Path $MingwRoot 'bin\g++.exe'
$gmpDll = Join-Path $MingwRoot 'bin\libgmp-10.dll'
$pthreadDll = Join-Path $MingwRoot 'bin\libwinpthread-1.dll'
$include = (Join-Path $MingwRoot 'include').Replace('\', '/')
$library = (Join-Path $MingwRoot 'lib').Replace('\', '/')
$expectedGmpSha256 = '37248CDA33845E7C5C35A574E57DA762DD0A8268F0270D179F30A33746809681'

foreach ($path in @($compiler, $gmpDll, $pthreadDll)) {
    if (-not (Test-Path -LiteralPath $path -PathType Leaf)) {
        throw "required current MinGW artifact is missing: $path"
    }
}
if ((Get-FileHash -LiteralPath $gmpDll -Algorithm SHA256).Hash -ne
    $expectedGmpSha256) {
    throw 'refusing to build the executor gate against a non-current GMP DLL'
}

New-Item -ItemType Directory -Force -Path $OutputDirectory | Out-Null
$objectDirectory = Join-Path $OutputDirectory 'executor-ab-objects'
New-Item -ItemType Directory -Force -Path $objectDirectory | Out-Null
$env:PATH = (Join-Path $MingwRoot 'bin') + ';' + $env:PATH

$sources = @(
    'tools/gpu-crt-frontier-production-abi-replay.cpp',
    'src/gpu/plugin/v2/GpuExecutorLoader.cpp',
    'src/gpu/plugin/v2/GpuJobBuilder.cpp',
    'src/gpu/plugin/v2/GpuResultAdapter.cpp',
    'src/gpu/GpuPipelineBridge.cpp'
)
$objects = @()
foreach ($relative in $sources) {
    $source = Join-Path $SourceRoot $relative
    if (-not (Test-Path -LiteralPath $source -PathType Leaf)) {
        throw "executor-gate source is missing: $source"
    }
    $object = Join-Path $objectDirectory (([IO.Path]::GetFileNameWithoutExtension($relative)) + '.o')
    & $compiler -std=gnu++17 -Wall -Wextra -Werror -O2 "-I$include" -c $source -o $object
    if ($LASTEXITCODE -ne 0) {
        throw "executor-gate compile failed: $relative exit=$LASTEXITCODE"
    }
    $objects += $object
}

$executable = Join-Path $OutputDirectory 'gpu-crt-frontier-production-abi-replay.exe'
& $compiler @objects "-L$library" -lgmp -static-libgcc -static-libstdc++ -o $executable
if ($LASTEXITCODE -ne 0) {
    throw "executor-gate link failed: exit=$LASTEXITCODE"
}

Copy-Item -LiteralPath $gmpDll -Destination (Join-Path $OutputDirectory 'libgmp-10.dll') -Force
Copy-Item -LiteralPath $pthreadDll -Destination (Join-Path $OutputDirectory 'libwinpthread-1.dll') -Force
Copy-Item -LiteralPath (Join-Path $SourceRoot 'tools\invoke-e03c3-executor-ab.ps1') -Destination $OutputDirectory -Force

[pscustomobject]@{
    status = 'BUILD_PASS'
    executable = $executable
    executable_sha256 = (Get-FileHash -LiteralPath $executable -Algorithm SHA256).Hash
    gmp_sha256 = (Get-FileHash -LiteralPath (Join-Path $OutputDirectory 'libgmp-10.dll') -Algorithm SHA256).Hash
    pthread_sha256 = (Get-FileHash -LiteralPath (Join-Path $OutputDirectory 'libwinpthread-1.dll') -Algorithm SHA256).Hash
    miner_e2e_claim = 0
} | ConvertTo-Json -Compress
