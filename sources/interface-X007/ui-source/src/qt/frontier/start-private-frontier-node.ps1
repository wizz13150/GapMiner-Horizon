[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)] [string] $RuntimeDirectory,
    [Parameter(Mandatory = $true)] [string] $StateDirectory,
    [Parameter(Mandatory = $true)] [string] $TaskName,
    [Parameter(Mandatory = $true)] [ValidatePattern('^[0-9a-fA-F]{64}$')] [string] $ExpectedBundleId,
    [Parameter(Mandatory = $true)] [ValidatePattern('^\d{1,3}(\.\d{1,3}){3}$')] [string] $LocalAddress,
    [ValidatePattern('^\d{1,3}(\.\d{1,3}){3}$')] [string] $PeerAddress,
    [ValidateRange(1, 65535)] [int] $RpcPort = 41397,
    [ValidateRange(1, 65535)] [int] $P2PPort = 42569,
    [switch] $Listen,
    [string[]] $SupersededTaskName = @()
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

function Quote-Argument([string] $Value)
{
    if ($Value.Length -gt 0 -and $Value -notmatch '[\s"]') { return $Value }
    return '"' + $Value.Replace('\', '\').Replace('"', '\"') + '"'
}

function Assert-PrivateV4([string] $Value, [string] $Name)
{
    $address = [Net.IPAddress]::Parse($Value)
    $bytes = $address.GetAddressBytes()
    $private = $bytes[0] -eq 10 -or
        ($bytes[0] -eq 172 -and $bytes[1] -ge 16 -and $bytes[1] -le 31) -or
        ($bytes[0] -eq 192 -and $bytes[1] -eq 168)
    if (-not $private) { throw "$Name is not RFC1918: $Value" }
}

$runtime = [IO.Path]::GetFullPath($RuntimeDirectory)
$state = [IO.Path]::GetFullPath($StateDirectory)
$ExpectedBundleId = $ExpectedBundleId.ToLowerInvariant()
Assert-PrivateV4 $LocalAddress 'LocalAddress'
if ($PeerAddress) { Assert-PrivateV4 $PeerAddress 'PeerAddress' }
if (-not (Get-NetIPAddress -AddressFamily IPv4 -IPAddress $LocalAddress -ErrorAction SilentlyContinue)) {
    throw "Local IPv4 address is not assigned to this host: $LocalAddress"
}
if (-not (Test-Path -LiteralPath $state)) { [void](New-Item -ItemType Directory -Path $state) }

$manifestPath = Join-Path $runtime 'runtime-manifest-v2.json'
$manifest = Get-Content -Raw -LiteralPath $manifestPath | ConvertFrom-Json
if ([string]$manifest.bundle_id -ne $ExpectedBundleId) { throw 'Runtime bundle ID mismatch' }
foreach ($name in @('gapcoind.exe', 'gapcoin-cli.exe')) {
    $entry = @($manifest.files | Where-Object { $_.path -eq $name })
    if ($entry.Count -ne 1) { throw "Missing unique manifest entry: $name" }
    $path = Join-Path $runtime $name
    $hash = (Get-FileHash -Algorithm SHA256 -LiteralPath $path).Hash.ToLowerInvariant()
    if ($hash -ne [string]$entry[0].sha256) { throw "Hash mismatch: $name" }
}

$daemon = Join-Path $runtime 'gapcoind.exe'
$cli = Join-Path $runtime 'gapcoin-cli.exe'
$userId = "$env:COMPUTERNAME\$env:USERNAME"
foreach ($oldTask in @($SupersededTaskName) + @($TaskName)) {
    if (-not $oldTask) { continue }
    if (Get-ScheduledTask -TaskName $oldTask -ErrorAction SilentlyContinue) {
        Stop-ScheduledTask -TaskName $oldTask -ErrorAction SilentlyContinue
        Unregister-ScheduledTask -TaskName $oldTask -Confirm:$false
    }
}
foreach ($process in @(Get-CimInstance Win32_Process | Where-Object {
    $_.Name -eq 'gapcoind.exe' -and $_.CommandLine -and
    $_.CommandLine.IndexOf($state, [StringComparison]::OrdinalIgnoreCase) -ge 0
})) {
    try { & $cli -testnet "-datadir=$state" stop 2>$null | Out-Null } catch { }
    for ($attempt = 0; $attempt -lt 40 -and (Get-Process -Id $process.ProcessId -ErrorAction SilentlyContinue); ++$attempt) {
        Start-Sleep -Milliseconds 250
    }
    if (Get-Process -Id $process.ProcessId -ErrorAction SilentlyContinue) {
        Stop-Process -Id $process.ProcessId -Force
    }
}

$arguments = @(
    '-testnet', "-datadir=$state", '-server=1',
    '-rpcbind=127.0.0.1', '-rpcallowip=127.0.0.1', "-rpcport=$RpcPort",
    "-port=$P2PPort", '-networkactive=1', "-listen=$([int][bool]$Listen)",
    '-discover=0', '-dnsseed=0', '-natpmp=0', '-onlynet=ipv4',
    '-disablewallet=1', '-printtoconsole=0'
)
if ($Listen) { $arguments += "-bind=${LocalAddress}:$P2PPort" }
if ($PeerAddress) { $arguments += "-connect=${PeerAddress}:$P2PPort" } else { $arguments += '-noconnect' }
$argumentLine = ($arguments | ForEach-Object { Quote-Argument $_ }) -join ' '

$action = New-ScheduledTaskAction -Execute $daemon -Argument $argumentLine -WorkingDirectory $runtime
$trigger = New-ScheduledTaskTrigger -AtLogOn -User $userId
$principal = New-ScheduledTaskPrincipal -UserId $userId -LogonType Interactive -RunLevel Limited
$settings = New-ScheduledTaskSettingsSet -RestartCount 999 -RestartInterval (New-TimeSpan -Minutes 1) `
    -ExecutionTimeLimit ([TimeSpan]::Zero) -MultipleInstances IgnoreNew
[void](Register-ScheduledTask -TaskName $TaskName -Action $action -Trigger $trigger -Principal $principal -Settings $settings)
Start-ScheduledTask -TaskName $TaskName

$savedPreference = $ErrorActionPreference
$ErrorActionPreference = 'Continue'
$ready = $false
for ($attempt = 0; $attempt -lt 120; ++$attempt) {
    Start-Sleep -Milliseconds 500
    $raw = & $cli -testnet "-datadir=$state" -rpcclienttimeout=3 getblockchaininfo 2>&1
    if ($LASTEXITCODE -eq 0) { $ready = $true; break }
}
$ErrorActionPreference = $savedPreference
if (-not $ready) { throw "RPC did not become ready: $($raw -join ' ')" }
$chain = ($raw -join "`n") | ConvertFrom-Json
$genesis = ((& $cli -testnet "-datadir=$state" getblockhash 0) -join "`n").Trim()
$network = ((& $cli -testnet "-datadir=$state" getnetworkinfo) -join "`n") | ConvertFrom-Json
$processes = @(Get-CimInstance Win32_Process | Where-Object {
    $_.Name -eq 'gapcoind.exe' -and $_.CommandLine -and
    $_.CommandLine.IndexOf($state, [StringComparison]::OrdinalIgnoreCase) -ge 0
})
if ($processes.Count -ne 1) { throw "Expected one node process; found $($processes.Count)" }
[ordered]@{
    host = $env:COMPUTERNAME
    pid = $processes[0].ProcessId
    session_id = $processes[0].SessionId
    task = $TaskName
    task_state = [string](Get-ScheduledTask -TaskName $TaskName).State
    runtime_bundle_id = $ExpectedBundleId
    state_directory = $state
    chain = $chain.chain
    blocks = $chain.blocks
    headers = $chain.headers
    genesis = $genesis
    networkactive = [bool]$network.networkactive
    listen = [bool]$Listen
    local_address = $LocalAddress
    peer_address = $PeerAddress
    rpc = "127.0.0.1:$RpcPort"
    p2p = if ($Listen) { "${LocalAddress}:$P2PPort" } else { 'connect-only' }
} | ConvertTo-Json
