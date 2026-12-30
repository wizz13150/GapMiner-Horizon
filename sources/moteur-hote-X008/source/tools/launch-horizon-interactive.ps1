param(
    [Parameter(Mandatory = $true)]
    [string]$Launcher,
    [int]$SessionId = 1
)

$ErrorActionPreference = 'Stop'

$source = @"
using System;
using System.Runtime.InteropServices;
using System.Text;

public static class HorizonInteractiveLaunch
{
    [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Unicode)]
    public struct STARTUPINFO
    {
        public int cb;
        public string lpReserved;
        public string lpDesktop;
        public string lpTitle;
        public int dwX, dwY, dwXSize, dwYSize, dwXCountChars, dwYCountChars;
        public int dwFillAttribute, dwFlags;
        public short wShowWindow, cbReserved2;
        public IntPtr lpReserved2, hStdInput, hStdOutput, hStdError;
    }

    [StructLayout(LayoutKind.Sequential)]
    public struct PROCESS_INFORMATION
    {
        public IntPtr hProcess, hThread;
        public int dwProcessId, dwThreadId;
    }

    [DllImport("advapi32.dll", SetLastError = true)]
    static extern bool OpenProcessToken(IntPtr process, uint access, out IntPtr token);

    [DllImport("advapi32.dll", SetLastError = true, CharSet = CharSet.Unicode)]
    static extern bool CreateProcessWithTokenW(
        IntPtr token, uint logonFlags, string application, StringBuilder commandLine,
        uint creationFlags, IntPtr environment, string currentDirectory,
        ref STARTUPINFO startupInfo, out PROCESS_INFORMATION processInformation);

    [DllImport("kernel32.dll", SetLastError = true)]
    static extern bool CloseHandle(IntPtr handle);

    public static int Run(IntPtr process, string application, string commandLine, string workingDirectory)
    {
        IntPtr token;
        if (!OpenProcessToken(process, 0x000B, out token))
            throw new System.ComponentModel.Win32Exception(Marshal.GetLastWin32Error());
        try
        {
            var startup = new STARTUPINFO();
            startup.cb = Marshal.SizeOf(startup);
            startup.lpDesktop = "winsta0\\default";
            PROCESS_INFORMATION created;
            var command = new StringBuilder(commandLine);
            if (!CreateProcessWithTokenW(token, 1, application, command, 0x08000000,
                                         IntPtr.Zero, workingDirectory, ref startup, out created))
                throw new System.ComponentModel.Win32Exception(Marshal.GetLastWin32Error());
            int pid = created.dwProcessId;
            CloseHandle(created.hThread);
            CloseHandle(created.hProcess);
            return pid;
        }
        finally
        {
            CloseHandle(token);
        }
    }
}
"@

Add-Type -TypeDefinition $source -Language CSharp
$shell = Get-Process -Name explorer -ErrorAction Stop |
    Where-Object SessionId -eq $SessionId |
    Select-Object -First 1
if (-not $shell) { throw "No explorer shell in session $SessionId" }

$resolvedLauncher = (Get-Item -LiteralPath $Launcher).FullName
$workingDirectory = Split-Path -LiteralPath $resolvedLauncher -Parent
$application = Join-Path $env:SystemRoot 'System32\cmd.exe'
$commandLine = 'cmd.exe /d /c ""' + $resolvedLauncher + '""'
[HorizonInteractiveLaunch]::Run(
    $shell.Handle, $application, $commandLine, $workingDirectory)
