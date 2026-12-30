$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest

Add-Type -TypeDefinition @'
using System;
using System.Runtime.InteropServices;

public static class NativeCredentialStore {
    [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Unicode)]
    public struct Credential {
        public UInt32 Flags;
        public UInt32 Type;
        public string TargetName;
        public string Comment;
        public System.Runtime.InteropServices.ComTypes.FILETIME LastWritten;
        public UInt32 CredentialBlobSize;
        public IntPtr CredentialBlob;
        public UInt32 Persist;
        public UInt32 AttributeCount;
        public IntPtr Attributes;
        public string TargetAlias;
        public string UserName;
    }

    [DllImport("Advapi32.dll", EntryPoint = "CredWriteW",
        CharSet = CharSet.Unicode, SetLastError = true)]
    public static extern bool CredWrite(ref Credential credential, UInt32 flags);
}
'@

$target = 'GapMiner/SteloPool'
$userName = 'wizz'
$secret = Read-Host -Prompt 'Stelo password' -AsSecureString
$blob = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($secret)
try {
    $credential = New-Object NativeCredentialStore+Credential
    $credential.Type = 1
    $credential.TargetName = $target
    $credential.UserName = $userName
    $credential.CredentialBlob = $blob
    $credential.CredentialBlobSize = [uint32][Runtime.InteropServices.Marshal]::ReadInt32($blob, -4)
    $credential.Persist = 2
    if (-not [NativeCredentialStore]::CredWrite([ref]$credential, 0)) {
        throw "CredWrite failed with Win32 error $([Runtime.InteropServices.Marshal]::GetLastWin32Error())"
    }
} finally {
    if ($blob -ne [IntPtr]::Zero) {
        [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($blob)
    }
}

[pscustomobject]@{
    target = $target
    username = $userName
    storage = 'Windows Credential Manager'
    plaintext_written = $false
} | ConvertTo-Json -Compress
