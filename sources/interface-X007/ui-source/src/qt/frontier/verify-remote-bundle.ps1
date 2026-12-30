[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string] $TransferDirectory,

    [Parameter(Mandatory = $true)]
    [string] $StageDirectory,

    [Parameter(Mandatory = $true)]
    [string] $FinalDirectory,

    [Parameter(Mandatory = $true)]
    [ValidatePattern('^[0-9a-fA-F]{64}$')]
    [string] $ExpectedZipSha256,

    [Parameter(Mandatory = $true)]
    [ValidatePattern('^[0-9a-fA-F]{64}$')]
    [string] $ExpectedBundleId,

    [Parameter(Mandatory = $true)]
    [ValidatePattern('^[0-9a-fA-F]{64}$')]
    [string] $ExpectedExecutableSha256
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$transfer = [IO.Path]::GetFullPath($TransferDirectory)
$stage = [IO.Path]::GetFullPath($StageDirectory)
$final = [IO.Path]::GetFullPath($FinalDirectory)
$allowedRoot = [IO.Path]::GetFullPath((Split-Path -Parent $final))

foreach ($path in @($transfer, $stage, $final)) {
    if (-not $path.StartsWith($allowedRoot + [IO.Path]::DirectorySeparatorChar,
                              [StringComparison]::OrdinalIgnoreCase)) {
        throw "Path escapes the selected deployment root: $path"
    }
}
$resumeStage = Test-Path -LiteralPath $stage
if (Test-Path -LiteralPath $final) {
    throw "Final directory already exists: $final"
}

$ExpectedZipSha256 = $ExpectedZipSha256.ToLowerInvariant()
$ExpectedBundleId = $ExpectedBundleId.ToLowerInvariant()
$ExpectedExecutableSha256 = $ExpectedExecutableSha256.ToLowerInvariant()
$zip = Join-Path $transfer 'frontier-client-p0-windows-x64.zip'
$manifestPath = Join-Path $transfer 'bundle-manifest-v0.json'
$zipHash = (Get-FileHash -Algorithm SHA256 -LiteralPath $zip).Hash.ToLowerInvariant()
if ($zipHash -ne $ExpectedZipSha256) {
    throw "ZIP hash mismatch: $zipHash"
}

$manifest = Get-Content -Raw -LiteralPath $manifestPath | ConvertFrom-Json
if ([string]$manifest.bundle_id -ne $ExpectedBundleId) {
    throw 'Manifest bundle ID mismatch'
}
if ([string]$manifest.executable_sha256 -ne $ExpectedExecutableSha256) {
    throw 'Manifest executable hash mismatch'
}
$manifestHash = (Get-FileHash -Algorithm SHA256 -LiteralPath $manifestPath).Hash.ToLowerInvariant()

if (-not $resumeStage) {
    Expand-Archive -LiteralPath $zip -DestinationPath $stage
}
$actualFiles = @(Get-ChildItem -LiteralPath $stage -Recurse -File)
if ($actualFiles.Count -ne [int]$manifest.file_count) {
    throw "File count mismatch: actual=$($actualFiles.Count) manifest=$($manifest.file_count)"
}

$byPath = @{}
foreach ($entry in $manifest.files) {
    $relative = [string]$entry.path
    if ($byPath.ContainsKey($relative)) {
        throw "Duplicate manifest path: $relative"
    }
    $byPath[$relative] = $entry
}

$canonical = [Text.StringBuilder]::new()
foreach ($entry in @($manifest.files | Sort-Object path)) {
    $relative = [string]$entry.path
    $candidate = [IO.Path]::GetFullPath((Join-Path $stage $relative.Replace('/', '\')))
    if (-not $candidate.StartsWith($stage + [IO.Path]::DirectorySeparatorChar,
                                   [StringComparison]::OrdinalIgnoreCase)) {
        throw "Manifest path escapes stage: $relative"
    }
    $item = Get-Item -LiteralPath $candidate
    if ([int64]$item.Length -ne [int64]$entry.size) {
        throw "Size mismatch: $relative"
    }
    $hash = (Get-FileHash -Algorithm SHA256 -LiteralPath $candidate).Hash.ToLowerInvariant()
    if ($hash -ne [string]$entry.sha256) {
        throw "Hash mismatch: $relative"
    }
    [void]$canonical.Append($relative).Append("`0").Append($item.Length).Append("`0").Append($hash).Append("`n")
}

foreach ($file in $actualFiles) {
    $relative = $file.FullName.Substring($stage.Length).TrimStart('\').Replace('\', '/')
    if (-not $byPath.ContainsKey($relative)) {
        throw "Unmanifested file: $relative"
    }
}

$sha = [Security.Cryptography.SHA256]::Create()
try {
    $digest = $sha.ComputeHash([Text.Encoding]::UTF8.GetBytes($canonical.ToString()))
    $derived = ([BitConverter]::ToString($digest).Replace('-', '')).ToLowerInvariant()
}
finally {
    $sha.Dispose()
}
if ($derived -ne $ExpectedBundleId) {
    throw "Derived bundle ID mismatch: $derived"
}

Move-Item -LiteralPath $stage -Destination $final
$exePath = Join-Path $final 'gapcoin-frontier.exe'
$exeHash = (Get-FileHash -Algorithm SHA256 -LiteralPath $exePath).Hash.ToLowerInvariant()
if ($exeHash -ne $ExpectedExecutableSha256) {
    throw "Post-move executable hash mismatch: $exeHash"
}

[ordered]@{
    zip_sha256 = $zipHash
    manifest_sha256 = $manifestHash
    bundle_id = $derived
    executable_sha256 = $exeHash
    file_count = $actualFiles.Count
    final_directory = $final
} | ConvertTo-Json
