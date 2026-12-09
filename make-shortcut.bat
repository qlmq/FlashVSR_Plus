@echo off
rem Create a "FlashVSR+" shortcut here (and, if you answer y, on the desktop and
rem in the Start menu) that starts the GUI
rem with the venv's pythonw.exe and no console window. Double-click this file;
rem run it again after moving the folder or recreating the venv.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0gui\make_shortcut.ps1"
pause
