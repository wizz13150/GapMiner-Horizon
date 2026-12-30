[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string] $UiDistribution,

    [Parameter(Mandatory = $true)]
    [string] $DaemonExecutable,

    [Parameter(Mandatory = $true)]
    [string] $CliExecutable,

    [Parameter(Mandatory = $true)]
    [string] $RuntimeDirectory,

    [Parameter(Mandatory = $true)]
    [string] $OutputDirectory
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

function Resolve-ExistingPath([string] $Path, [string] $Kind)
{
    $resolved = [IO.Path]::GetFullPath($Path)
    if (-not (Test-Path -LiteralPath $resolved -PathType $Kind)) {
        throw "Required path does not exist: $resolved"
    }
    return $resolved
}

$ui = Resolve-ExistingPath $UiDistribution 'Container'
$daemon = Resolve-ExistingPath $DaemonExecutable 'Leaf'
$cli = Resolve-ExistingPath $CliExecutable 'Leaf'
$runtime = Resolve-ExistingPath $RuntimeDirectory 'Container'
$output = [IO.Path]::GetFullPath($OutputDirectory)
[void](New-Item -ItemType Directory -Path $output -Force)

$stage = Join-Path $output ('.frontier-observatory-runtime-stage-' + [guid]::NewGuid().ToString('N'))
[void](New-Item -ItemType Directory -Path $stage)

try {
    Copy-Item -Path (Join-Path $ui '*') -Destination $stage -Recurse
    Copy-Item -LiteralPath $daemon -Destination (Join-Path $stage 'gapcoind.exe')
    Copy-Item -LiteralPath $cli -Destination (Join-Path $stage 'gapcoin-cli.exe')
    foreach ($name in @('libgmp-10.dll', 'libsqlite3-0.dll')) {
        Copy-Item -LiteralPath (Join-Path $runtime $name) -Destination (Join-Path $stage $name)
    }

    $entries = @()
    $canonical = [Text.StringBuilder]::new()
    $total = [int64]0
    foreach ($file in @(Get-ChildItem -LiteralPath $stage -Recurse -File | Sort-Object FullName)) {
        $relative = $file.FullName.Substring($stage.Length).TrimStart('\').Replace('\', '/')
        $hash = (Get-FileHash -Algorithm SHA256 -LiteralPath $file.FullName).Hash.ToLowerInvariant()
        $total += [int64]$file.Length
        $entries += [ordered]@{
            path = $relative
            size = [int64]$file.Length
            sha256 = $hash
        }
        [void]$canonical.Append($relative).Append("`0").Append($file.Length).Append("`0").Append($hash).Append("`n")
    }

    $sha = [Security.Cryptography.SHA256]::Create()
    try {
        $digest = $sha.ComputeHash([Text.Encoding]::UTF8.GetBytes($canonical.ToString()))
    }
    finally {
        $sha.Dispose()
    }
    $bundleId = ([BitConverter]::ToString($digest).Replace('-', '')).ToLowerInvariant()
    $final = Join-Path $output ('frontier-observatory-runtime-' + $bundleId.Substring(0, 16))
    if (Test-Path -LiteralPath $final) {
        throw "Create-only package already exists: $final"
    }

    $manifest = [ordered]@{
        schema = 'gapcoin-frontier-observatory-runtime-v2'
        bundle_id = $bundleId
        created_utc = [DateTime]::UtcNow.ToString('o')
        file_count = $entries.Count
        total_bytes = $total
        roles = [ordered]@{
            observatory = 'gapcoin-frontier.exe'
            daemon = 'gapcoind.exe'
            cli = 'gapcoin-cli.exe'
            datadir = 'rpc-data'
            chain = 'test'
            rpc_bind = '127.0.0.1'
            rpc_port = 41397
            legacy_wallet_policy = 'separate-process-separate-datadir-separate-mainnet-ports'
        }
        files = $entries
    }
    $manifestPath = Join-Path $stage 'runtime-manifest-v2.json'
    $manifest | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath $manifestPath -Encoding utf8NoBOM

    Move-Item -LiteralPath $stage -Destination $final
    [ordered]@{
        bundle_id = $bundleId
        final_directory = $final
        manifest = (Join-Path $final 'runtime-manifest-v2.json')
        file_count = $entries.Count
        total_bytes = $total
    } | ConvertTo-Json
}
catch {
    if (Test-Path -LiteralPath $stage) {
        Remove-Item -LiteralPath $stage -Recurse -Force
    }
    throw
}
