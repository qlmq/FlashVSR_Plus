' Start the FlashVSR+ GUI without a console window (double-click this file).
' Runs the venv's pythonw from this folder. Machine-specific environment
' variables (TEMP, ...) go in .env next to this file; the
' GUI loads it with python-dotenv and its jobs inherit the variables.
Option Explicit
Dim shell, fso, root, env, venv
Set shell = CreateObject("WScript.Shell")
Set fso = CreateObject("Scripting.FileSystemObject")
root = fso.GetParentFolderName(WScript.ScriptFullName)
venv = root & "\.venv"
Set env = shell.Environment("Process")
env("VIRTUAL_ENV") = venv
env("PATH") = venv & "\Scripts;" & env("PATH")
shell.CurrentDirectory = root
shell.Run """" & venv & "\Scripts\pythonw.exe"" -m gui", 0, False
