[CmdletBinding()]
param()

$ErrorActionPreference = 'Stop'

$projectRoot = 'C:\Gapcoin\GapMiner-Unified'
$headPath = Join-Path $projectRoot 'GAPMINER-EXECUTION-HEAD.json'
$digestPath = Join-Path $projectRoot 'GAPMINER-EXECUTION-HEAD.sha256'
$activeLedgerPath = 'C:\Users\toto\.codex\ACTIVE-REQUEST-LEDGER.md'
$roleRoot = 'C:\Users\toto\.codex\gapminer-causal-roles'
$roleManifestPath = Join-Path $roleRoot 'ROLE-CONTENT-MANIFEST.sha256'
$failures = [System.Collections.Generic.List[string]]::new()

function Add-Failure([string]$message) {
    $script:failures.Add($message)
}

function Assert-BoundedFile(
    [string]$Path,
    [long]$MaximumBytes,
    [string]$Label
) {
    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) {
        Add-Failure "$Label missing: $Path"
        return $null
    }
    $item = Get-Item -LiteralPath $Path
    if ($item.Length -gt $MaximumBytes) {
        Add-Failure "$Label oversized: $($item.Length) > $MaximumBytes"
    }
    return $item
}

function Assert-Artifact(
    [object]$Artifact,
    [string]$Label
) {
    $path = [string]$Artifact.path
    if ([string]::IsNullOrWhiteSpace($path)) {
        Add-Failure "$Label has no path"
        return
    }
    $native = $path.Replace('/', '\')
    if (-not (Test-Path -LiteralPath $native -PathType Leaf)) {
        Add-Failure "$Label missing: $native"
        return
    }
    $item = Get-Item -LiteralPath $native
    if ($null -ne $Artifact.bytes -and [long]$Artifact.bytes -ne $item.Length) {
        Add-Failure "$Label byte mismatch: expected $($Artifact.bytes), got $($item.Length)"
    }
    if ($null -ne $Artifact.sha256) {
        $actual = (Get-FileHash -LiteralPath $native -Algorithm SHA256).Hash
        if ($actual -ne [string]$Artifact.sha256) {
            Add-Failure "$Label hash mismatch: $native"
        }
    }
}

$headItem = Assert-BoundedFile $headPath 16384 'execution head'
$digestItem = Assert-BoundedFile $digestPath 1024 'execution head digest'
if ($null -eq $headItem -or $null -eq $digestItem) {
    throw ($failures -join [Environment]::NewLine)
}

$digestLine = (Get-Content -LiteralPath $digestPath -TotalCount 1).Trim()
$expectedHeadHash = ($digestLine -split '\s+')[0].ToUpperInvariant()
$actualHeadHash = (Get-FileHash -LiteralPath $headPath -Algorithm SHA256).Hash
if ($expectedHeadHash -ne $actualHeadHash) {
    Add-Failure 'execution head digest mismatch'
}

$head = Get-Content -LiteralPath $headPath -Raw | ConvertFrom-Json
if ($head.schema -ne 'gapminer-execution-head-v1') {
    Add-Failure "unexpected execution head schema: $($head.schema)"
}
if ($head.state -ne 'READY_FOR_EXPLICIT_GO') {
    Add-Failure "execution head is not ready: $($head.state)"
}

Assert-Artifact $head.authority.plan_v2 'Plan V2'
Assert-Artifact $head.authority.evidence_manifest 'evidence manifest'
foreach ($artifact in $head.authority.governing_chain) {
    Assert-Artifact $artifact "governing file $($artifact.path)"
}
Assert-Artifact $head.selected_cursor.proposal 'selected cursor proposal'
Assert-Artifact $head.selected_cursor.preflight 'selected cursor preflight'
Assert-Artifact $head.selected_cursor.sealed_host_evidence 'sealed host evidence'
Assert-Artifact $head.golden_runtime.authority_receipt 'golden runtime receipt'
Assert-Artifact $head.golden_runtime.live_validation 'live golden validation receipt'
Assert-Artifact $head.go_protocol.readiness_validator 'readiness validator'

$manifestPath = ([string]$head.authority.evidence_manifest.path).Replace('/', '\')
$manifestItem = Assert-BoundedFile $manifestPath 65536 'evidence manifest'
if ($null -ne $manifestItem) {
    $manifest = Get-Content -LiteralPath $manifestPath -Raw | ConvertFrom-Json
    Assert-Artifact $manifest.plan 'manifest Plan V2'
    Assert-Artifact $manifest.generator 'manifest generator'
    Assert-Artifact $manifest.primary_source_pack 'manifest primary source pack'
}

$globalAgents = Get-Item -LiteralPath 'C:\Users\toto\.codex\AGENTS.md'
$projectAgents = Get-Item -LiteralPath (Join-Path $projectRoot 'AGENTS.md')
$instructionBytes = $globalAgents.Length + $projectAgents.Length
if ($instructionBytes -gt 32768) {
    Add-Failure "combined global/project AGENTS exceed 32768 bytes: $instructionBytes"
}
foreach ($override in @(
    'C:\Users\toto\.codex\AGENTS.override.md',
    (Join-Path $projectRoot 'AGENTS.override.md')
)) {
    if ((Test-Path -LiteralPath $override -PathType Leaf) -and
        (Get-Item -LiteralPath $override).Length -gt 0) {
        Add-Failure "non-empty override shadows the pinned AGENTS chain: $override"
    }
}
Assert-BoundedFile 'C:\Users\toto\.codex\COMPACTION-BOOTSTRAP.md' 8192 'global bootstrap' | Out-Null
Assert-BoundedFile (Join-Path $projectRoot 'GAPMINER-COMPACTION-BOOTSTRAP.md') 8192 'project bootstrap' | Out-Null

$ledgerItem = Assert-BoundedFile $activeLedgerPath 32768 'active request ledger'
if ($null -ne $ledgerItem) {
    $ledger = Get-Content -LiteralPath $activeLedgerPath -Raw
    foreach ($requestId in $head.active_request_ids) {
        if ($ledger -notmatch [regex]::Escape([string]$requestId)) {
            Add-Failure "active request missing from ledger: $requestId"
        }
    }
}

$roleManifestItem = Assert-BoundedFile $roleManifestPath 8192 'role content manifest'
if ($null -ne $roleManifestItem) {
    foreach ($line in Get-Content -LiteralPath $roleManifestPath) {
        if ([string]::IsNullOrWhiteSpace($line)) { continue }
        if ($line -notmatch '^([0-9a-fA-F]{64})\s+(.+)$') {
            Add-Failure "invalid role manifest line: $line"
            continue
        }
        $expected = $Matches[1].ToUpperInvariant()
        $rolePath = Join-Path $roleRoot $Matches[2]
        if (-not (Test-Path -LiteralPath $rolePath -PathType Leaf)) {
            Add-Failure "role file missing: $rolePath"
            continue
        }
        $actual = (Get-FileHash -LiteralPath $rolePath -Algorithm SHA256).Hash
        if ($expected -ne $actual) {
            Add-Failure "role file hash mismatch: $rolePath"
        }
    }
}

$liveRuntimeGate = 'REQUIRED_AFTER_GO_BEFORE_FIRST_MUTATION'
try {
    $liveObservedValue = $head.golden_runtime.live_validation.observed_at
    $liveObserved = if ($liveObservedValue -is [DateTimeOffset]) {
        $liveObservedValue
    } elseif ($liveObservedValue -is [DateTime]) {
        [DateTimeOffset]$liveObservedValue
    } else {
        [DateTimeOffset]::ParseExact(
            [string]$liveObservedValue,
            'yyyy-MM-ddTHH:mm:sszzz',
            [Globalization.CultureInfo]::InvariantCulture
        )
    }
    $liveAge = [DateTimeOffset]::Now - $liveObserved
    if ($head.golden_runtime.live_validation.result -eq 'PASS_GOLDEN_RUNTIME_IDENTITY_LIVE' -and
        $liveAge.TotalMinutes -le 5 -and $liveAge.TotalSeconds -ge -5) {
        $liveRuntimeGate = 'PASS_FRESH_LESS_THAN_FIVE_MINUTES'
    }
} catch {
    $liveRuntimeGate = 'REQUIRED_INVALID_OR_MISSING_TIMESTAMP'
}

$result = [ordered]@{
    schema = 'gapminer-go-readiness-result-v1'
    status = if ($failures.Count -eq 0) { 'PASS_READY_FOR_EXPLICIT_GO' } else { 'FAIL' }
    checked_at_local = (Get-Date).ToString('yyyy-MM-ddTHH:mm:sszzz')
    head_sha256 = $actualHeadHash
    plan_step = $head.selected_cursor.plan_step
    preflight = $head.selected_cursor.preflight.result
    instruction_chain_bytes = $instructionBytes
    live_runtime_gate = $liveRuntimeGate
    failures = @($failures)
}
$result | ConvertTo-Json -Depth 6

if ($failures.Count -ne 0) { exit 1 }
