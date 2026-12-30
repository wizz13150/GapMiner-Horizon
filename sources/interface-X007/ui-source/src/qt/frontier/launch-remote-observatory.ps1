[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string] $FinalDirectory,

    [Parameter(Mandatory = $true)]
    [string] $TaskName,

    [Parameter(Mandatory = $true)]
    [ValidatePattern('^[0-9a-fA-F]{64}$')]
    [string] $ExpectedExecutableSha256,

    [string] $SupersededTaskName,

    [string] $SupersededDirectory
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$final = [IO.Path]::GetFullPath($FinalDirectory)
$exe = Join-Path $final 'gapcoin-frontier.exe'
$expected = $ExpectedExecutableSha256.ToLowerInvariant()
$actual = (Get-FileHash -Algorithm SHA256 -LiteralPath $exe).Hash.ToLowerInvariant()
if ($actual -ne $expected) {
    throw "Executable hash mismatch: $actual"
}

if ($SupersededTaskName) {
    $oldTask = Get-ScheduledTask -TaskName $SupersededTaskName -ErrorAction SilentlyContinue
    if ($oldTask) {
        Stop-ScheduledTask -TaskName $SupersededTaskName -ErrorAction SilentlyContinue
        if ($SupersededDirectory) {
            $oldRoot = [IO.Path]::GetFullPath($SupersededDirectory)
            for ($attempt = 0; $attempt -lt 30; ++$attempt) {
                $old = @(Get-CimInstance Win32_Process | Where-Object {
                    $_.Name -eq 'gapcoin-frontier.exe' -and
                    $_.ExecutablePath -and
                    $_.ExecutablePath.StartsWith($oldRoot, [StringComparison]::OrdinalIgnoreCase)
                })
                if ($old.Count -eq 0) { break }
                Start-Sleep -Milliseconds 200
            }
            $old = @(Get-CimInstance Win32_Process | Where-Object {
                $_.Name -eq 'gapcoin-frontier.exe' -and
                $_.ExecutablePath -and
                $_.ExecutablePath.StartsWith($oldRoot, [StringComparison]::OrdinalIgnoreCase)
            })
            foreach ($process in $old) {
                Stop-Process -Id $process.ProcessId -Force
            }
        }
        Unregister-ScheduledTask -TaskName $SupersededTaskName -Confirm:$false
    }
}

if (Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue) {
    throw "Task already exists: $TaskName"
}
if (Get-CimInstance Win32_Process | Where-Object {
        $_.Name -eq 'gapcoin-frontier.exe' -and $_.ExecutablePath -eq $exe
    }) {
    throw 'Observatory executable is already running'
}

$screenshot = Join-Path $final 'frontier-observatory-remote.png'
$evidence = Join-Path $final 'rpc-snapshot-remote.json'
foreach ($output in @($screenshot, $evidence)) {
    if (Test-Path -LiteralPath $output) {
        throw "Create-only output already exists: $output"
    }
}

$arguments = "--cli $final\gapcoin-cli.exe --datadir $final\rpc-data " +
             "--screenshot $screenshot --evidence $evidence"
$action = New-ScheduledTaskAction -Execute $exe -Argument $arguments -WorkingDirectory $final
$trigger = New-ScheduledTaskTrigger -Once -At (Get-Date).AddMinutes(10)
$userId = "$env:COMPUTERNAME\$env:USERNAME"
$principal = New-ScheduledTaskPrincipal -UserId $userId -LogonType Interactive -RunLevel Limited
[void](Register-ScheduledTask -TaskName $TaskName -Action $action -Trigger $trigger -Principal $principal)
Start-ScheduledTask -TaskName $TaskName

$ready = $false
for ($attempt = 0; $attempt -lt 60; ++$attempt) {
    Start-Sleep -Milliseconds 500
    $process = @(Get-CimInstance Win32_Process | Where-Object {
        $_.Name -eq 'gapcoin-frontier.exe' -and $_.ExecutablePath -eq $exe
    })
    if ($process.Count -eq 1 -and
        (Test-Path -LiteralPath $screenshot) -and
        (Test-Path -LiteralPath $evidence)) {
        $ready = $true
        break
    }
}
if (-not $ready) {
    throw 'Interactive Observatory or create-only outputs did not appear in 30 seconds'
}

$process = @(Get-CimInstance Win32_Process | Where-Object {
    $_.Name -eq 'gapcoin-frontier.exe' -and $_.ExecutablePath -eq $exe
})
[ordered]@{
    host = $env:COMPUTERNAME
    user = $userId
    pid = $process[0].ProcessId
    session_id = $process[0].SessionId
    task_state = [string](Get-ScheduledTask -TaskName $TaskName).State
    executable_sha256 = $actual
    screenshot_sha256 = (Get-FileHash -Algorithm SHA256 -LiteralPath $screenshot).Hash.ToLowerInvariant()
    evidence_sha256 = (Get-FileHash -Algorithm SHA256 -LiteralPath $evidence).Hash.ToLowerInvariant()
} | ConvertTo-Json
