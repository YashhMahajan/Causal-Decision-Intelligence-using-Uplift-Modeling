@echo off
rem Windows launcher. First run sets everything up (a few minutes); later runs start in seconds.
cd /d "%~dp0"

set "PY="
where py >nul 2>nul && set "PY=py -3"
if not defined PY ( where python >nul 2>nul && set "PY=python" )
if not defined PY (
  echo.
  echo   Python 3.9 or newer was not found.
  echo   Install it from https://www.python.org/downloads/ ^(tick "Add Python to PATH"^) then run this file again.
  pause
  exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
  echo   Setting up ^(first run only^)...
  %PY% -m venv .venv || ( echo   Could not create the environment. & pause & exit /b 1 )
)
if not exist ".venv\.gui_ready" (
  echo   Installing packages ^(first run only, a few minutes^)...
  ".venv\Scripts\python.exe" -m pip install --quiet --upgrade pip
  ".venv\Scripts\python.exe" -m pip install --quiet -r gui\requirements.txt || ( echo   Install failed. Check your internet connection. & pause & exit /b 1 )
  echo ok> ".venv\.gui_ready"
)
".venv\Scripts\python.exe" -m gui.server %*
pause
