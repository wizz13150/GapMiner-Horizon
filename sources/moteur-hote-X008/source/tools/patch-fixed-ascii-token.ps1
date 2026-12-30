param(
    [Parameter(Mandatory = $true)] [string]$InputPath,
    [Parameter(Mandatory = $true)] [string]$OutputPath,
    [Parameter(Mandatory = $true)] [string]$OldToken,
    [Parameter(Mandatory = $true)] [string]$NewToken
)

$ErrorActionPreference = 'Stop'
if ($OldToken.Length -ne $NewToken.Length -or $OldToken.Length -eq 0) {
    throw 'Replacement tokens must be non-empty and exactly equal in length.'
}

$bytes = [IO.File]::ReadAllBytes((Resolve-Path -LiteralPath $InputPath))
$old = [Text.Encoding]::ASCII.GetBytes($OldToken)
$new = [Text.Encoding]::ASCII.GetBytes($NewToken)
$matches = New-Object System.Collections.Generic.List[int]

for ($offset = 0; $offset -le $bytes.Length - $old.Length; ++$offset) {
    $equal = $true
    for ($index = 0; $index -lt $old.Length; ++$index) {
        if ($bytes[$offset + $index] -ne $old[$index]) {
            $equal = $false
            break
        }
    }
    if ($equal) {
        $matches.Add($offset)
        $offset += $old.Length - 1
    }
}

if ($matches.Count -ne 1) {
    throw "Expected exactly one token occurrence, observed $($matches.Count)."
}
[Array]::Copy($new, 0, $bytes, $matches[0], $new.Length)
[IO.File]::WriteAllBytes($OutputPath, $bytes)

[pscustomobject]@{
    input = (Resolve-Path -LiteralPath $InputPath).Path
    output = (Resolve-Path -LiteralPath $OutputPath).Path
    offset = $matches[0]
    bytes = $bytes.Length
} | ConvertTo-Json -Compress
