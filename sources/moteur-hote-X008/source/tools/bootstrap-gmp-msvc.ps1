[CmdletBinding()]
param(
    [string]$Destination,
    [switch]$Force
)

$ErrorActionPreference = 'Stop'

$repoRoot = Split-Path -Parent $PSScriptRoot
if ([string]::IsNullOrWhiteSpace($Destination)) {
    $Destination = Join-Path $repoRoot '.deps\gmp-msvc-6.3.0-2'
}

$packageUri = 'https://mirror.msys2.org/mingw/ucrt64/mingw-w64-ucrt-x86_64-gmp-6.3.0-2-any.pkg.tar.zst'
$packageSha256 = 'E82A75968A556484A50084578238A84EB60FB93E34986FD6695C537975BD39EA'
$zstdUri = 'https://github.com/facebook/zstd/releases/download/v1.5.7/zstd-v1.5.7-win64.zip'
$zstdSha256 = 'ACB4E8111511749DC7A3EBEDCA9B04190E37A17AFEB73F55D4425DBF0B90FAD9'
$cache = Join-Path $repoRoot '.deps\downloads'
$package = Join-Path $cache 'mingw-w64-ucrt-x86_64-gmp-6.3.0-2-any.pkg.tar.zst'
$extractRoot = Join-Path $Destination '.extract'
$includeDir = Join-Path $Destination 'include'
$libraryDir = Join-Path $Destination 'lib'
$binaryDir = Join-Path $Destination 'bin'
$header = Join-Path $includeDir 'gmp.h'
$runtime = Join-Path $binaryDir 'libgmp-10.dll'
$importLibrary = Join-Path $libraryDir 'gmp.lib'
$stamp = Join-Path $Destination 'PINNED-SOURCE.txt'

if (-not $Force -and
    (Test-Path -LiteralPath $header) -and
    (Test-Path -LiteralPath $runtime) -and
    (Test-Path -LiteralPath $importLibrary) -and
    (Test-Path -LiteralPath $stamp)) {
    [pscustomobject]@{
        Root = (Resolve-Path -LiteralPath $Destination).Path
        Header = $header
        ImportLibrary = $importLibrary
        Runtime = $runtime
        PackageSha256 = $packageSha256
    }
    return
}

New-Item -ItemType Directory -Force -Path $cache, $Destination,
    $extractRoot, $includeDir, $libraryDir, $binaryDir | Out-Null

if (-not (Test-Path -LiteralPath $package)) {
    Invoke-WebRequest -Uri $packageUri -OutFile $package
}
$actualHash = (Get-FileHash -LiteralPath $package -Algorithm SHA256).Hash
if ($actualHash -ne $packageSha256) {
    throw "Pinned GMP package hash mismatch: $actualHash"
}

if ($Force -or -not (Test-Path -LiteralPath (Join-Path $extractRoot 'ucrt64\include\gmp.h'))) {
    & tar.exe -xf $package -C $extractRoot
    if ($LASTEXITCODE -ne 0) {
        $zstdArchive = Join-Path $cache 'zstd-v1.5.7-win64.zip'
        $zstdRoot = Join-Path $repoRoot '.deps\tools\zstd-v1.5.7-win64'
        if (-not (Test-Path -LiteralPath $zstdArchive)) {
            Invoke-WebRequest -Uri $zstdUri -OutFile $zstdArchive
        }
        $zstdHash = (Get-FileHash -LiteralPath $zstdArchive -Algorithm SHA256).Hash
        if ($zstdHash -ne $zstdSha256) {
            throw "Pinned Zstandard package hash mismatch: $zstdHash"
        }
        if (-not (Test-Path -LiteralPath $zstdRoot)) {
            Expand-Archive -LiteralPath $zstdArchive -DestinationPath $zstdRoot
        }
        $zstd = Get-ChildItem -LiteralPath $zstdRoot -Recurse -Filter zstd.exe |
            Select-Object -First 1
        if ($null -eq $zstd) {
            throw 'Pinned Zstandard archive does not contain zstd.exe.'
        }
        $savedPath = $env:PATH
        try {
            $env:PATH = $zstd.Directory.FullName + ';' + $env:PATH
            & tar.exe -xf $package -C $extractRoot
            if ($LASTEXITCODE -ne 0) {
                throw "Failed to extract the pinned GMP package after installing pinned Zstandard (exit $LASTEXITCODE)."
            }
        } finally {
            $env:PATH = $savedPath
        }
    }
}

Copy-Item -LiteralPath (Join-Path $extractRoot 'ucrt64\include\gmp.h') -Destination $header -Force
Copy-Item -LiteralPath (Join-Path $extractRoot 'ucrt64\bin\libgmp-10.dll') -Destination $runtime -Force

$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
if (-not (Test-Path -LiteralPath $vswhere)) {
    throw 'Visual Studio Installer vswhere.exe was not found.'
}
$visualStudio = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if ([string]::IsNullOrWhiteSpace($visualStudio)) {
    throw 'Visual Studio C++ x64 tools were not found.'
}
$developerCommand = Join-Path $visualStudio 'Common7\Tools\VsDevCmd.bat'

$exportsText = Join-Path $Destination 'gmp-exports.txt'
$dumpCommand = '"{0}" -arch=x64 -host_arch=x64 >nul && dumpbin.exe /nologo /exports "{1}" > "{2}"' -f $developerCommand, $runtime, $exportsText
& cmd.exe /d /s /c $dumpCommand
if ($LASTEXITCODE -ne 0) {
    throw "dumpbin failed with exit code $LASTEXITCODE."
}

$exports = Get-Content -LiteralPath $exportsText | ForEach-Object {
    if ($_ -match '^\s*\d+\s+[0-9A-Fa-f]+\s+[0-9A-Fa-f]+\s+(\S+)\s*$') {
        $matches[1]
    }
} | Where-Object { $_ -like '__gmp*' } | Sort-Object -Unique
if (@($exports).Count -lt 100) {
    throw "Only $(@($exports).Count) GMP exports were discovered; refusing an incomplete import library."
}

$dataExports = @(
    '__gmp_allocate_func', '__gmp_bits_per_limb', '__gmp_errno',
    '__gmp_free_func', '__gmp_reallocate_func', '__gmp_version'
)
$definition = Join-Path $Destination 'libgmp-10.def'
$definitionLines = @('LIBRARY libgmp-10.dll', 'EXPORTS')
foreach ($name in $exports) {
    $suffix = if ($dataExports -contains $name) { ' DATA' } else { '' }
    $definitionLines += "  $name$suffix"
}
Set-Content -LiteralPath $definition -Value $definitionLines -Encoding ascii

$libCommand = '"{0}" -arch=x64 -host_arch=x64 >nul && lib.exe /nologo /machine:x64 /def:"{1}" /out:"{2}"' -f $developerCommand, $definition, $importLibrary
& cmd.exe /d /s /c $libCommand
if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $importLibrary)) {
    throw "MSVC import-library generation failed (exit $LASTEXITCODE)."
}

@(
    "URI=$packageUri"
    "SHA256=$packageSha256"
    'PACKAGE=mingw-w64-ucrt-x86_64-gmp 6.3.0-2'
    "ZSTD_SHA256=$zstdSha256"
    "EXPORTS=$(@($exports).Count)"
) | Set-Content -LiteralPath $stamp -Encoding ascii

[pscustomobject]@{
    Root = (Resolve-Path -LiteralPath $Destination).Path
    Header = $header
    ImportLibrary = $importLibrary
    Runtime = $runtime
    PackageSha256 = $packageSha256
}
