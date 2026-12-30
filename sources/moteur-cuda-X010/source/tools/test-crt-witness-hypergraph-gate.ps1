param(
    [ValidateRange(1,128)][int]$Neighbours = 8,
    [ValidateRange(1,1000000)][int]$TailPrimes = 2000,
    [ValidateRange(1,4096)][int]$TrainWorks = 4,
    [ValidateRange(1,4096)][int]$HoldoutWorks = 4
)

$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
$compiler = 'C:\msys64\mingw64\bin\g++.exe'
if (-not (Test-Path -LiteralPath $compiler)) { throw "Missing compiler: $compiler" }
$temp = Join-Path ([IO.Path]::GetTempPath()) ('crt-witness-hypergraph-' + [guid]::NewGuid().ToString('N'))
$binary = Join-Path $temp 'crt-witness-hypergraph-gate.exe'
New-Item -ItemType Directory -Path $temp | Out-Null
try {
    $env:PATH = 'C:\msys64\mingw64\bin;' + $env:PATH
    & $compiler -std=c++17 -O3 -Wall -Wextra -Wpedantic -Werror -Wno-deprecated-declarations `
        (Join-Path $PSScriptRoot 'crt-witness-hypergraph-gate.cpp') `
        (Join-Path $repo 'src\PoWCore\src\PoWUtils.cpp') `
        -I (Join-Path $repo 'src') -o $binary -lmpfr -lgmpxx -lgmp -lcrypto
    if ($LASTEXITCODE -ne 0) { throw "Compilation failed: $LASTEXITCODE" }
    & $binary --seed (Join-Path $repo 'crt\crt-22m-512s-761-verified.txt') `
        --neighbours $Neighbours --tail-primes $TailPrimes `
        --train-works $TrainWorks --holdout-works $HoldoutWorks
    if ($LASTEXITCODE -ne 0) { throw "Gate failed: $LASTEXITCODE" }
} finally {
    if (Test-Path -LiteralPath $temp) { Remove-Item -LiteralPath $temp -Recurse -Force }
}
