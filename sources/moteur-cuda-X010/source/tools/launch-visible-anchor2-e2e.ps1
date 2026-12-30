$ErrorActionPreference = 'Stop'

$env:GAPMINER_GPU_CRT_CERTIFIED_ENDPOINT_PAIRS = '1'
$env:GAPMINER_GPU_CRT_ANCHORED_ENDPOINT_FALLBACK = '1'
$env:GAPMINER_CRT_SPARSE_RANK_QUEUE = '1'
$env:GAPMINER_CRT_SPARSE_BINARY_EXPONENT = '1'

$env:GAPMINER_CRT_PACER_PROBES = '0'
$env:GAPMINER_CRT_SPARSE_MACRO_SIEVE_CACHE = '0'
$env:GAPMINER_CRT_PACER_SPARSE_TAIL_CALENDAR = '0'
$env:GAPMINER_CRT_PACER_SORTED_TAIL_TAPE = '0'

$env:GAPMINER_CRT_CAUSAL_TRACE = '1'
$env:GAPMINER_CRT_CAUSAL_TRACE_FILE = Join-Path $PSScriptRoot 'anchor2-m30-causal.log'

$launcher = Join-Path $PSScriptRoot 'launch-visible-w5-b4096-rebind.ps1'
if (-not (Test-Path -LiteralPath $launcher)) {
    throw "Stable launch contract missing from candidate stage: $launcher"
}

& $launcher
