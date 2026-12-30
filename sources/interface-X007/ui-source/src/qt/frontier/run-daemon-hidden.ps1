[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string] $Executable,

    [Parameter(Mandatory = $true)]
    [string] $WorkingDirectory,

    [Parameter(Mandatory = $true)]
    [ValidatePattern('^[A-Za-z0-9+/=]+$')]
    [string] $ArgumentsBase64
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$exe = [IO.Path]::GetFullPath($Executable)
$working = [IO.Path]::GetFullPath($WorkingDirectory)
if (-not (Test-Path -LiteralPath $exe -PathType Leaf)) {
    throw "Daemon executable is absent: $exe"
}
if (-not (Test-Path -LiteralPath $working -PathType Container)) {
    throw "Daemon working directory is absent: $working"
}

function ConvertTo-WindowsCommandLineArgument([string] $Value) {
    if ($Value -notmatch '[\s"]') {
        return $Value
    }
    return '"' + ($Value -replace '(\\*)"', '$1$1\"' -replace '(\\+)$', '$1$1') + '"'
}

$start = [Diagnostics.ProcessStartInfo]::new()
$start.FileName = $exe
$start.WorkingDirectory = $working
$start.UseShellExecute = $false
$start.CreateNoWindow = $true
$start.WindowStyle = [Diagnostics.ProcessWindowStyle]::Hidden
$decodedArguments = [Text.Encoding]::UTF8.GetString(
    [Convert]::FromBase64String($ArgumentsBase64)) | ConvertFrom-Json
$daemonArguments = @($decodedArguments | ForEach-Object { [string] $_ })
if ($daemonArguments.Count -eq 0) {
    throw 'The hidden Frontier daemon argument vector is empty.'
}
$start.Arguments = (@($daemonArguments | ForEach-Object {
    ConvertTo-WindowsCommandLineArgument $_
}) -join ' ')

$process = [Diagnostics.Process]::new()
$process.StartInfo = $start
if (-not $process.Start()) {
    throw 'The hidden Frontier daemon did not start.'
}
$process.WaitForExit()
exit $process.ExitCode
