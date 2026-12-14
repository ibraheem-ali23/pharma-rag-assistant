@echo off
rem PharmaLens one-click launcher (Windows): starts the server and opens http://127.0.0.1:8000 in the browser.
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\activate.bat" (
  echo [PharmaLens] .venv not found. Create it first:
  echo     python -m venv .venv
  echo     .venv\Scripts\python -m pip install -r requirements.txt
  exit /b 1
)
call ".venv\Scripts\activate.bat"
python scripts\launch.py %*
set "EXITCODE=%ERRORLEVEL%"
endlocal & exit /b %EXITCODE%
