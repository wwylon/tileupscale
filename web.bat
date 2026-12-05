@echo off
setlocal EnableExtensions
cd /d "%~dp0"
title Upscale Web

set "PORT=8787"
set "EXTRA="

if /i "%~1"=="--help" goto :help
if /i "%~1"=="-h" goto :help
if "%~1"=="/?" goto :help
if /i "%~1"=="--port" (
  if "%~2"=="" (
    echo Missing port after --port.
    exit /b 1
  )
  set "PORT=%~2"
  shift
  shift
)
:collect_extra
if "%~1"=="" goto :have_args
set "EXTRA=%EXTRA% %~1"
shift
goto :collect_extra
:have_args

set "URL=http://127.0.0.1:%PORT%/en/"

rem Prefer a real Windows python.exe (Ctrl+C reaches uvicorn more reliably than py).
rem Skip PATH entries that cannot import numpy (common: MSYS python without pip/deps).
set "PY_LAUNCH="
for /f "delims=" %%P in ('where python 2^>nul') do (
  "%%P" -c "import numpy" >nul 2>&1
  if not errorlevel 1 (
    set "PY_LAUNCH=%%P"
    goto :have_py
  )
)
where py >nul 2>&1
if not errorlevel 1 (
  py -3 -c "import numpy" >nul 2>&1
  if not errorlevel 1 set "PY_LAUNCH=py -3"
)
:have_py
if not defined PY_LAUNCH (
  echo No usable Python 3 with numpy found.
  echo Install deps with:  py -3 -m pip install -e ".[server]"
  echo Or:  uv sync --locked --extra server
  echo Or fix PATH so Windows Python comes before MSYS.
  exit /b 1
)

netstat -ano | findstr ":%PORT% " | findstr LISTENING >nul
if not errorlevel 1 (
  echo Port %PORT% is already in use:
  netstat -ano | findstr ":%PORT% " | findstr LISTENING
  echo Run stop-web.bat to free it, or: web.bat --port N
  exit /b 1
)

echo Serving on %URL%
echo Waiting until the server is ready, then opening the browser...
echo Close this window or run stop-web.bat to stop the server.
echo GPU tip: for shared-card work prefer tq task upscale/upscale-serve-8787 so VRAM is reserved.
echo.

rem Start serve in the background of this console, wait for HTTP 200, then open the browser.
rem Keeps server logs in this window; Ctrl+C / closing the window stops the server.
start /b "" %PY_LAUNCH% -m tileupscale serve --host 127.0.0.1 --port %PORT%%EXTRA%

powershell -NoProfile -Command ^
  "$url = '%URL%';" ^
  "$deadline = (Get-Date).AddSeconds(60);" ^
  "do {" ^
  "  try {" ^
  "    $r = Invoke-WebRequest -Uri $url -UseBasicParsing -TimeoutSec 1;" ^
  "    if ($r.StatusCode -eq 200) { exit 0 }" ^
  "  } catch {}" ^
  "  Start-Sleep -Milliseconds 250" ^
  "} while ((Get-Date) -lt $deadline);" ^
  "Write-Host 'Server did not become ready within 60s.'; exit 1"
if errorlevel 1 (
  echo.
  echo Failed to start. Install server extras:
  echo   %PY_LAUNCH% -m pip install -e ".[server]"
  echo Or run stop-web.bat and try again.
  exit /b 1
)

start "" "%URL%"

rem Keep this window open while the server is listening (start /b already exited).
:wait_loop
timeout /t 2 /nobreak >nul
powershell -NoProfile -Command ^
  "if (Get-NetTCPConnection -LocalPort %PORT% -State Listen -ErrorAction SilentlyContinue) { exit 0 } else { exit 1 }"
if not errorlevel 1 goto wait_loop

echo.
echo Server stopped.
exit /b 0

:help
echo web.bat [--port N] [extra serve args...]
echo   Start the Upscale web UI on http://127.0.0.1:%PORT%/en/ (default port %PORT%).
echo   Binds 127.0.0.1 only. Refuses to start if the port is already listening.
echo   Stop with stop-web.bat. For GPU-reserved serve use tq: upscale/upscale-serve-8787.
exit /b 0
