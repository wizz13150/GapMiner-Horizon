param(
    [ValidateRange(1, 4096)]
    [int]$Works = 4
)

$ErrorActionPreference = 'Stop'
$repoRoot = Split-Path -Parent $PSScriptRoot
$compiler = 'C:\msys64\mingw64\bin\g++.exe'
if (-not (Test-Path -LiteralPath $compiler)) {
    throw "Required compiler not found: $compiler"
}

$tempRoot = Join-Path ([System.IO.Path]::GetTempPath()) (
    'gapminer-full-crt-portfolio-' + [guid]::NewGuid().ToString('N'))
$binary = Join-Path $tempRoot 'target-aware-full-crt-portfolio-gate.exe'
$fixtureRoot = Join-Path $tempRoot 'crt'
New-Item -ItemType Directory -Path $fixtureRoot -Force | Out-Null

try {
    $env:PATH = 'C:\msys64\mingw64\bin;' + $env:PATH
    & $compiler `
        -std=c++17 -O2 -Wall -Wextra -Wpedantic -Werror `
        -Wno-deprecated-declarations `
        (Join-Path $PSScriptRoot 'target-aware-full-crt-portfolio-gate.cpp') `
        (Join-Path $repoRoot 'src\CrtGeometryIdentity.cpp') `
        (Join-Path $repoRoot 'src\PoWCore\src\PoWUtils.cpp') `
        -I (Join-Path $repoRoot 'src') `
        -o $binary -lmpfr -lgmp -lcrypto
    if ($LASTEXITCODE -ne 0) {
        throw "Compilation failed with exit code $LASTEXITCODE"
    }

    & $binary --crt-root (Join-Path $repoRoot 'crt') --works $Works
    if ($LASTEXITCODE -ne 0) {
        throw "Finite gate failed with exit code $LASTEXITCODE"
    }

    Copy-Item -LiteralPath (Join-Path $repoRoot 'crt\crt-22m-512s-761-verified.txt') `
        -Destination (Join-Path $fixtureRoot 'crt-22m-512s-761-verified.txt')
    Copy-Item -LiteralPath (Join-Path $repoRoot 'crt\crt-30m-512s-anchor-first-1230-20260824.txt') `
        -Destination (Join-Path $fixtureRoot 'crt-30m-512s-anchor-first-1230-20260824.txt')
    Add-Content -LiteralPath (Join-Path $fixtureRoot 'crt-22m-512s-761-verified.txt') `
        -Value 'malformed: must-fail-closed'

    $savedPreference = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        $malformedOutput = & $binary --crt-root $fixtureRoot --works 1 2>&1
        $malformedExit = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $savedPreference
    }
    if ($malformedExit -eq 0) {
        throw 'Malformed whole-gate fixture was accepted'
    }
    $malformedText = $malformedOutput -join "`n"
    if ($malformedText -notmatch 'fail_closed=1' -or
        $malformedText -notmatch 'selection_published=0' -or
        $malformedText -match 'GATE_END') {
        throw 'Malformed whole-gate fallback did not fail closed before publication'
    }
    Write-Output "MALFORMED_FALLBACK status=PASS exit_code=$malformedExit selection_published=0"
} finally {
    if (Test-Path -LiteralPath $tempRoot) {
        Remove-Item -LiteralPath $tempRoot -Recurse -Force
    }
}
