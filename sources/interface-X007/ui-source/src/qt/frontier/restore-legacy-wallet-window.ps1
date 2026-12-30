[CmdletBinding()]
param(
    [int] $ProcessId = 7980,
    [string] $ReceiptPath = 'C:\Gapcoin\frontier-observatory-v2-runtime\legacy-wallet-restore.json'
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

Add-Type @"
using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using System.Text;
public static class LegacyWalletWindows {
    public delegate bool EnumProc(IntPtr h, IntPtr l);
    [DllImport("user32.dll")] public static extern bool EnumWindows(EnumProc cb, IntPtr l);
    [DllImport("user32.dll")] public static extern uint GetWindowThreadProcessId(IntPtr h, out uint p);
    [DllImport("user32.dll")] public static extern bool ShowWindowAsync(IntPtr h, int command);
    [DllImport("user32.dll")] public static extern bool SetForegroundWindow(IntPtr h);
    [DllImport("user32.dll", CharSet=CharSet.Unicode)] public static extern int GetWindowText(IntPtr h, StringBuilder b, int n);
    public static object[] Restore(uint target) {
        var result = new List<object>();
        EnumWindows((h, l) => {
            uint pid;
            GetWindowThreadProcessId(h, out pid);
            if (pid == target) {
                var title = new StringBuilder(512);
                GetWindowText(h, title, title.Capacity);
                string name = title.ToString();
                bool isWallet = name.StartsWith("Gapcoin Core - Wallet", StringComparison.Ordinal);
                bool shown = ShowWindowAsync(h, isWallet ? 9 : 0);
                bool foreground = isWallet && SetForegroundWindow(h);
                result.Add(new { handle=h.ToInt64(), title=name, isWallet, shown, foreground });
            }
            return true;
        }, IntPtr.Zero);
        return result.ToArray();
    }
}
"@

$process = Get-Process -Id $ProcessId -ErrorAction Stop
if ($process.ProcessName -ne 'gapcoin-qt') {
    throw "PID $ProcessId is not gapcoin-qt."
}
$windows = @([LegacyWalletWindows]::Restore([uint32]$ProcessId))
if ($windows.Count -eq 0) {
    throw "No top-level wallet window exists for PID $ProcessId."
}
$receipt = [ordered]@{
    schema = 'gapcoin-legacy-wallet-window-restore-v1'
    observed_utc = [DateTime]::UtcNow.ToString('o')
    pid = $ProcessId
    session_id = $process.SessionId
    responding = $process.Responding
    windows = $windows
}
[IO.File]::WriteAllText($ReceiptPath,
    ($receipt | ConvertTo-Json -Depth 6),
    [Text.UTF8Encoding]::new($false))
$receipt | ConvertTo-Json -Depth 6 -Compress
