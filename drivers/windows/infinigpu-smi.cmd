@echo off
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0infinigpu-smi.ps1" %*
