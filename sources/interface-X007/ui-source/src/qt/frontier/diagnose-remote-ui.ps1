[CmdletBinding()]
param()

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$names = @('gapcoin-qt.exe', 'gapcoin-frontier.exe', 'gapcoind.exe', 'gapcoin-cli.exe')
$cim = @(Get-CimInstance Win32_Process | Where-Object { $_.Name -in $names })
$cpuBefore = @{}
foreach ($item in $cim) {
    $process = Get-Process -Id $item.ProcessId -ErrorAction SilentlyContinue
    if ($process) { $cpuBefore[$item.ProcessId] = [double]$process.CPU }
}
Start-Sleep -Seconds 2

'=== PROCESSES ==='
foreach ($item in $cim) {
    $process = Get-Process -Id $item.ProcessId -ErrorAction SilentlyContinue
    if (-not $process) { continue }
    $before = if ($cpuBefore.ContainsKey($item.ProcessId)) { $cpuBefore[$item.ProcessId] } else { [double]$process.CPU }
    [ordered]@{
        name = $item.Name
        pid = $item.ProcessId
        session_id = $item.SessionId
        executable = $item.ExecutablePath
        command_line = $item.CommandLine
        responding = $process.Responding
        main_window_title = $process.MainWindowTitle
        main_window_handle = $process.MainWindowHandle
        start_time = $process.StartTime.ToUniversalTime().ToString('o')
        cpu_delta_seconds_over_2s = [math]::Round(([double]$process.CPU - $before), 6)
        working_set_bytes = [int64]$process.WorkingSet64
        private_bytes = [int64]$process.PrivateMemorySize64
        threads = $process.Threads.Count
        handles = $process.HandleCount
    } | ConvertTo-Json -Compress
}

'=== TCP ==='
foreach ($item in $cim) {
    $connections = @(Get-NetTCPConnection -OwningProcess $item.ProcessId -ErrorAction SilentlyContinue |
        Sort-Object State, LocalPort, RemoteAddress)
    if ($connections.Count -eq 0) {
        "pid=$($item.ProcessId) name=$($item.Name) tcp=NONE"
        continue
    }
    foreach ($connection in $connections) {
        "pid=$($item.ProcessId) name=$($item.Name) state=$($connection.State) " +
        "local=$($connection.LocalAddress):$($connection.LocalPort) " +
        "remote=$($connection.RemoteAddress):$($connection.RemotePort)"
    }
}

'=== SESSIONS ==='
quser 2>&1

'=== SCHEDULED TASKS ==='
Get-ScheduledTask | Where-Object {
    $_.TaskName -like '*Frontier*' -or $_.TaskName -like '*Gapcoin*'
} | Select-Object TaskName, State | Format-Table -AutoSize

'=== INSTALL DIRECTORY ==='
$install = 'C:\Program Files\Gapcoin'
if (Test-Path -LiteralPath $install) {
    Get-ChildItem -LiteralPath $install -Force -File |
        Select-Object Name, Length, LastWriteTime | Format-Table -AutoSize
} else {
    'INSTALL_DIRECTORY_ABSENT'
}

'=== DATA DIRECTORY CANDIDATES ==='
$roots = @(
    (Join-Path $env:APPDATA 'Gapcoin'),
    (Join-Path $env:APPDATA 'Riecoin'),
    (Join-Path $env:LOCALAPPDATA 'Gapcoin'),
    (Join-Path $env:LOCALAPPDATA 'Riecoin')
) | Select-Object -Unique
$logs = @()
foreach ($root in $roots) {
    if (-not (Test-Path -LiteralPath $root)) {
        "ABSENT $root"
        continue
    }
    "PRESENT $root"
    Get-ChildItem -LiteralPath $root -Force -ErrorAction SilentlyContinue |
        Select-Object FullName, Length, LastWriteTime | Format-Table -AutoSize
    $logs += @(Get-ChildItem -LiteralPath $root -Recurse -Depth 3 -Filter debug.log -File -ErrorAction SilentlyContinue)
}

'=== DEBUG LOG TAILS ==='
foreach ($log in @($logs | Sort-Object FullName -Unique)) {
    "--- LOG path=$($log.FullName) bytes=$($log.Length) modified_utc=$($log.LastWriteTimeUtc.ToString('o')) ---"
    Get-Content -LiteralPath $log.FullName -Tail 140 -ErrorAction SilentlyContinue
}

'=== RECENT APPLICATION ERRORS ==='
Get-WinEvent -FilterHashtable @{LogName='Application'; StartTime=(Get-Date).AddDays(-2)} -ErrorAction SilentlyContinue |
    Where-Object {
        $_.LevelDisplayName -in @('Error', 'Critical') -and
        ($_.Message -match 'gapcoin|riecoin' -or $_.ProviderName -match 'Application Error')
    } |
    Select-Object -First 20 TimeCreated, ProviderName, Id, LevelDisplayName, Message |
    Format-List
