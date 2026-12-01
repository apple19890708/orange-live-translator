@echo off
rem Orange Live Translate installer: runs install.ps1 next to this file.
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0install.ps1" %*
