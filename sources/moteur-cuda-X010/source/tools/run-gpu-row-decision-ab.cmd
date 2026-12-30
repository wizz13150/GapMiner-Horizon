@echo off
setlocal EnableExtensions DisableDelayedExpansion

if "%~1"=="" (
  echo ERROR: missing GPU UUID
  exit /b 2
)

set "GPU_UUID=%~1"
set "GPU_LABEL=%~2"
set "RUN_SECONDS=%~3"
if not defined GPU_LABEL set "GPU_LABEL=%GPU_UUID%"
if not defined RUN_SECONDS set "RUN_SECONDS=150"

title GapMiner GPU-CRT row-decision A-B - %GPU_LABEL% - shift 512 merit 22
cd /d "%~dp0"

set "RPC_CONF=C:\Users\wizz\AppData\Roaming\Gapcoin\gapcoin.conf"
set "RPC_USER="
set "RPC_PASS="
for /f "tokens=1,* delims==" %%A in ('findstr /b /c:"rpcuser=" "%RPC_CONF%"') do set "RPC_USER=%%B"
for /f "tokens=1,* delims==" %%A in ('findstr /b /c:"rpcpassword=" "%RPC_CONF%"') do set "RPC_PASS=%%B"
if not defined RPC_USER (
  echo ERROR: rpcuser missing
  pause
  exit /b 2
)
if not defined RPC_PASS (
  echo ERROR: rpcpassword missing
  pause
  exit /b 2
)

if not exist "%~dp0results" mkdir "%~dp0results"

call :run_one raw 1
if errorlevel 1 goto failed
call :run_one decision 0
if errorlevel 1 goto failed

echo.
echo ===== ROW-DECISION A-B COMPLETE - %GPU_LABEL% =====
pause
exit /b 0

:failed
echo.
echo ===== ROW-DECISION A-B FAILED - %GPU_LABEL% =====
pause
exit /b 1

:run_one
set "PHASE=%~1"
set "DISABLE_DECISIONS=%~2"
set "GAPMINER_GPU_CRT_DISABLE_EMPTY_ROW_DECISIONS=%DISABLE_DECISIONS%"
if exist "%~dp0stats.csv" del /q "%~dp0stats.csv"
echo.
echo ===== TEST START ^| %GPU_LABEL% ^| %PHASE% ^| rows 256 ^| %RUN_SECONDS%s =====
start "" /b "%~dp0gapminer-row-ab.exe" -o http://127.0.0.1 -p 31397 -u "%RPC_USER%" -x "%RPC_PASS%" --shift 512 --mode gpu --crt "%~dp0crt-22m-512s.txt" --gpu-uuid "%GPU_UUID%" --gpu-dev 0 --crt-batch-rows 256 -e -j 2 --stats-csv
if errorlevel 1 exit /b %ERRORLEVEL%

powershell.exe -NoProfile -NonInteractive -Command "Start-Sleep -Seconds %RUN_SECONDS%"
taskkill /f /im gapminer-row-ab.exe >nul 2>nul
powershell.exe -NoProfile -NonInteractive -Command "Start-Sleep -Milliseconds 500"
if not exist "%~dp0stats.csv" (
  echo ERROR: %PHASE% produced no stats.csv
  exit /b 3
)
move /y "%~dp0stats.csv" "%~dp0results\stats-%PHASE%.csv" >nul
echo ===== TEST END ^| %GPU_LABEL% ^| %PHASE% =====
exit /b 0
