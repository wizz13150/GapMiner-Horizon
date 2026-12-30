[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)] [string] $CliPath,
    [Parameter(Mandatory = $true)] [string] $DataDir,
    [Parameter(Mandatory = $true)] [string] $OutputPath,
    [ValidateRange(2, 512)] [int] $LookbackBlocks = 64,
    [ValidateRange(1000, 30000)] [int] $PollMilliseconds = 5000,
    [switch] $Once
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$expectedChain = 'test'
$expectedGenesis = '44bbd1908c09ebeb2c420698d8443f75ead2b51d642b02efe2d82d8e32d22db6'
$cli = [IO.Path]::GetFullPath($CliPath)
$dataDirectory = [IO.Path]::GetFullPath($DataDir)
$output = [IO.Path]::GetFullPath($OutputPath)
$outputDirectory = Split-Path -Parent $output
if (-not (Test-Path -LiteralPath $cli -PathType Leaf)) { throw "CLI absent: $cli" }
if (-not (Test-Path -LiteralPath $dataDirectory -PathType Container)) { throw "Datadir absent: $dataDirectory" }
if (-not (Test-Path -LiteralPath $outputDirectory -PathType Container)) {
    [void](New-Item -ItemType Directory -Path $outputDirectory)
}
$log = "$output.relay.log"
$utf8 = [Text.UTF8Encoding]::new($false)
$cache = @{}

function Invoke-FrontierRpc([string[]] $Arguments)
{
    $base = @('-testnet', "-datadir=$dataDirectory", '-rpcclienttimeout=5')
    $text = (& $cli @base @Arguments 2>&1 | Out-String).Trim()
    if ($LASTEXITCODE -ne 0) { throw "RPC $($Arguments[0]) failed: $text" }
    return $text
}

function Read-Header([int64] $Height)
{
    $hash = Invoke-FrontierRpc @('getblockhash', [string]$Height)
    if ($hash -notmatch '^[0-9a-f]{64}$') { throw "Malformed hash at height $Height" }
    $header = Invoke-FrontierRpc @('getblockheader', $hash) | ConvertFrom-Json
    if ([int64]$header.height -ne $Height -or [string]$header.hash -ne $hash) {
        throw "Header identity mismatch at height $Height"
    }
    if ([string]$header.work_type -ne 'frontier-hash-window-v0') {
        throw "Target curve undefined for non-Frontier height $Height"
    }
    $q48 = [string]$header.required_merit_q48
    if ($q48 -notmatch '^[1-9][0-9]*$') { throw "required_merit_q48 absent at height $Height" }
    [uint64]$parsedQ48 = 0
    if (-not [uint64]::TryParse($q48, [ref]$parsedQ48) -or $parsedQ48 -eq 0) {
        throw "required_merit_q48 invalid at height $Height"
    }
    $blockTime = [int64]$header.time
    $confirmations = [int64]$header.confirmations
    if ($blockTime -le 0 -or $confirmations -lt 0) { throw "Header provenance incomplete at height $Height" }
    return [pscustomobject]@{
        height = $Height
        block_hash = $hash
        block_time = $blockTime
        work_type = 'frontier-hash-window-v0'
        confirmations = $confirmations
        required_merit_q48 = $q48
        previousblockhash = if ($Height -gt 0) { [string]$header.previousblockhash } else { '' }
    }
}

while ($true) {
    try {
        $chain = Invoke-FrontierRpc @('getblockchaininfo') | ConvertFrom-Json
        $genesis = Invoke-FrontierRpc @('getblockhash', '0')
        if ([string]$chain.chain -ne $expectedChain -or $genesis -ne $expectedGenesis) {
            throw 'Foreign chain identity rejected'
        }
        $tipHeight = [int64]$chain.blocks
        $startHeight = [Math]::Max([int64]0, $tipHeight - $LookbackBlocks + 1)
        $tipHash = Invoke-FrontierRpc @('getblockhash', [string]$tipHeight)
        if ($cache.ContainsKey($tipHeight) -and $cache[$tipHeight].block_hash -ne $tipHash) {
            $cache.Clear()
        }
        foreach ($height in @($cache.Keys)) {
            if ([int64]$height -lt $startHeight -or [int64]$height -gt $tipHeight) {
                $cache.Remove($height)
            }
        }
        for ($height = $startHeight; $height -le $tipHeight; ++$height) {
            if (-not $cache.ContainsKey([int64]$height)) {
                $cache[[int64]$height] = Read-Header $height
            }
        }
        $points = [Collections.Generic.List[object]]::new()
        $previous = $null
        for ($height = $startHeight; $height -le $tipHeight; ++$height) {
            $header = $cache[[int64]$height]
            if ($null -ne $previous -and $header.previousblockhash -ne $previous.block_hash) {
                $cache.Clear()
                throw "Reorg/link mismatch at height $height"
            }
            $points.Add([ordered]@{
                height = [int64]$header.height
                block_hash = [string]$header.block_hash
                block_time = [int64]$header.block_time
                work_type = [string]$header.work_type
                confirmations = [int64]$header.confirmations
                required_merit_q48 = [string]$header.required_merit_q48
            })
            $previous = $header
        }
        $snapshot = [ordered]@{
            schema = 'gapcoin-frontier-target-curve-v1'
            source = [ordered]@{
                rpc = 'getblockhash+getblockheader'
                chain = $expectedChain
                genesis = $expectedGenesis
            }
            observed_utc = [DateTime]::UtcNow.ToString('yyyy-MM-ddTHH:mm:ss.fffZ')
            points = $points
        }
        $temporary = Join-Path $outputDirectory ('.target-curve-' + [Guid]::NewGuid().ToString('N') + '.tmp')
        [IO.File]::WriteAllText($temporary, ($snapshot | ConvertTo-Json -Depth 6 -Compress), $utf8)
        Move-Item -LiteralPath $temporary -Destination $output -Force
        if ($Once) { break }
    }
    catch {
        [IO.File]::AppendAllText($log,
            ('{0:o} {1}{2}' -f [DateTime]::UtcNow, $_.Exception.Message, [Environment]::NewLine),
            $utf8)
        if ($Once) { throw }
    }
    Start-Sleep -Milliseconds $PollMilliseconds
}
