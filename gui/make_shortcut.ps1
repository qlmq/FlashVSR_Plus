# Create "FlashVSR+" shortcuts that start the GUI with the venv's pythonw.exe
# (no console window). Run through make-shortcut.bat in the repository root.
#
# The shortcut goes to the repository folder; the desktop and the Start menu
# get one too if you answer y (-Folders replaces all of this). Shortcuts
# carry the GUI's AppUserModelID, so a shortcut pinned to the taskbar and the
# running window share one taskbar button and the FlashVSR+ icon.
param([string[]]$Folders)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$pythonw = Join-Path $root '.venv\Scripts\pythonw.exe'
$icon = Join-Path $root 'gui\assets\icon.ico'
$appId = 'FlashVSRPlus.GUI'   # gui/__main__.py sets the same ID

if (-not (Test-Path $pythonw)) {
    Write-Host "Not found: $pythonw"
    Write-Host 'Create the venv first (see docs/installation.md).'
    exit 1
}
function Confirm-Yes([string]$question) {
    $answer = Read-Host "$question [y/N]"
    return $answer -match '^\s*y(es)?\s*$'
}

if (-not $Folders) {
    $Folders = @($root)
    if (Confirm-Yes 'Also create one on the desktop?') {
        $Folders += [Environment]::GetFolderPath('Desktop')
    }
    if (Confirm-Yes 'Also create one in the Start menu?') {
        $Folders += [Environment]::GetFolderPath('Programs')
    }
}

Add-Type -TypeDefinition @'
using System;
using System.Runtime.InteropServices;
using System.Runtime.InteropServices.ComTypes;

public static class ShortcutAppId
{
    [StructLayout(LayoutKind.Sequential, Pack = 4)]
    struct PropertyKey { public Guid FormatId; public uint PropertyId; }

    // PROPVARIANT holding a VT_LPWSTR (24 bytes on x64).
    [StructLayout(LayoutKind.Explicit)]
    struct PropVariant
    {
        [FieldOffset(0)] public ushort Type;
        [FieldOffset(8)] public IntPtr Pointer;
        [FieldOffset(16)] public IntPtr Unused;
    }

    [ComImport, Guid("886D8EEB-8CF2-4446-8D02-CDBA1DBDCF99"),
     InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    interface IPropertyStore
    {
        void GetCount(out uint count);
        void GetAt(uint index, out PropertyKey key);
        void GetValue(ref PropertyKey key, out PropVariant value);
        void SetValue(ref PropertyKey key, ref PropVariant value);
        void Commit();
    }

    [ComImport, Guid("00021401-0000-0000-C000-000000000046")]
    class ShellLink { }

    public static void Set(string path, string appId)
    {
        object link = new ShellLink();
        try
        {
            ((IPersistFile)link).Load(path, 2 /* STGM_READWRITE */);
            // PKEY_AppUserModel_ID
            PropertyKey key = new PropertyKey {
                FormatId = new Guid("9F4C2855-9F79-4B39-A8D0-E1D42DE1D5F3"), PropertyId = 5 };
            PropVariant value = new PropVariant {
                Type = 31 /* VT_LPWSTR */, Pointer = Marshal.StringToCoTaskMemUni(appId) };
            try
            {
                IPropertyStore store = (IPropertyStore)link;
                store.SetValue(ref key, ref value);
                store.Commit();
            }
            finally { Marshal.FreeCoTaskMem(value.Pointer); }
            ((IPersistFile)link).Save(path, true);
        }
        finally { Marshal.ReleaseComObject(link); }
    }
}
'@

$shell = New-Object -ComObject WScript.Shell
foreach ($folder in $Folders) {
    if (-not (Test-Path $folder)) { New-Item -ItemType Directory -Path $folder | Out-Null }
    $path = Join-Path $folder 'FlashVSR+.lnk'
    $link = $shell.CreateShortcut($path)
    $link.TargetPath = $pythonw
    $link.Arguments = '-m gui'
    $link.WorkingDirectory = $root
    $link.IconLocation = "$icon,0"
    $link.Description = 'FlashVSR+ batch GUI'
    $link.Save()
    [ShortcutAppId]::Set($path, $appId)
    Write-Host "Created: $path"
}
