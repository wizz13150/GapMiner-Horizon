[CmdletBinding()]
param(
    [string]$GmpRoot = $env:GAPMINER_GMP_ROOT,
    [string]$Architectures = '86',
    [ValidateSet('Release', 'RelWithDebInfo', 'Debug')]
    [string]$Configuration = 'Release',
    [string]$Generator = 'Visual Studio 17 2022'
)

$ErrorActionPreference = 'Stop'

$repoRoot = Split-Path -Parent $PSScriptRoot
$buildRoot = Join-Path $repoRoot 'build\cuda'

if ([string]::IsNullOrWhiteSpace($GmpRoot)) {
    $bootstrap = Join-Path $PSScriptRoot 'bootstrap-gmp-msvc.ps1'
    $dependency = & $bootstrap |
        Where-Object { $_.PSObject.Properties.Name -contains 'Root' } |
        Select-Object -Last 1
    if ($null -eq $dependency) {
        throw 'The GMP bootstrap did not return a dependency root.'
    }
    $GmpRoot = $dependency.Root
}

if ([string]::IsNullOrWhiteSpace($GmpRoot)) {
    throw 'No MSVC-compatible GMP root was found. Pass -GmpRoot explicitly.'
}

$cmake = Get-Command cmake.exe -ErrorAction SilentlyContinue
if ($null -eq $cmake) {
    throw 'cmake.exe is not available on PATH.'
}

$nvcc = Get-Command nvcc.exe -ErrorAction SilentlyContinue
if ($null -eq $nvcc) {
    $nvcc = Get-ChildItem -Path 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v*\bin\nvcc.exe' -ErrorAction SilentlyContinue |
        Sort-Object FullName -Descending |
        Select-Object -First 1
}
if ($null -eq $nvcc) {
    throw 'nvcc.exe was not found.'
}

$virtualCapability = ($Architectures -split ';' | Select-Object -First 1) -replace '-.*$', ''
$runtimeDll = Join-Path $GmpRoot 'bin\libgmp-10.dll'

$configureArguments = @(
    '-S', $repoRoot,
    '-B', $buildRoot,
    '-G', $Generator,
    '-A', 'x64',
    "-DCMAKE_CUDA_COMPILER=$($nvcc.Source)",
    "-DGMP_ROOT=$GmpRoot",
    "-DGMP_RUNTIME_DLL=$runtimeDll",
    "-DGAPMINER_CUDA_ARCHITECTURES=$Architectures",
    "-DGAPMINER_CUDA_PTX_MIN_CC=$virtualCapability"
)
& $cmake.Source @configureArguments
if ($LASTEXITCODE -ne 0) {
    throw "CUDA configuration failed with exit code $LASTEXITCODE."
}

& $cmake.Source --build $buildRoot --config $Configuration --parallel
if ($LASTEXITCODE -ne 0) {
    throw "CUDA build failed with exit code $LASTEXITCODE."
}

$dll = Join-Path $buildRoot "bin\$Configuration\gapminer-cuda.dll"
if (-not (Test-Path -LiteralPath $dll)) {
    $dll = Join-Path $buildRoot 'bin\gapminer-cuda.dll'
}
if (-not (Test-Path -LiteralPath $dll)) {
    throw 'CUDA build completed but gapminer-cuda.dll was not produced.'
}

$hash = Get-FileHash -LiteralPath $dll -Algorithm SHA256
[pscustomobject]@{
    Dll = $dll
    Sha256 = $hash.Hash
    Architectures = $Architectures
    Configuration = $Configuration
    GmpRoot = $GmpRoot
}
