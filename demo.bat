@echo off
setlocal
cd /d "%~dp0"
set "PYTHONPATH="
set "PYTHONNOUSERSITE=1"
where pixi >nul 2>nul || (
  echo Install Pixi from https://pixi.sh and reopen the terminal.
  pause
  exit /b 1
)
pixi run demo %*
if errorlevel 1 (
  pause
  exit /b 1
)
