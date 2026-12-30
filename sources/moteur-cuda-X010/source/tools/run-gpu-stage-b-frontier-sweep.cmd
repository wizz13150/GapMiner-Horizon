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
if not defined RUN_SECONDS set "RUN_SECONDS=45"

title GapMiner Stage-B frontier sweep - %GPU_LABEL% - shift 512 merit 22
cd /d "%~dp0"
set "GAPMINER_CRT_DEVICE_WAVEFRONT=1"
set "GAPMINER_RESULT_JOURNAL=%~dp0gapminer-results.jsonl"

set "RPC_CONF=C:\Users\wizz\AppData\Roaming\Gapcoin\gapcoin.conf"
set "RPC_USER="
set "RPC_PASS="
for /f "tokens=1,* delims==" %%A in ('findstr /b /c:"rpcuser=" "%RPC_CONF%"') do set "RPC_USER=%%B"
for /f "tokens=1,* delims==" %%A in ('findstr /b /c:"rpcpassword=" "%RPC_CONF%"') do set "RPC_PASS=%%B"
if not defined RPC_USER exit /b 2
if not defined RPC_PASS exit /b 2

if not exist "%~dp0results" mkdir "%~dp0results"
call :run_one 1024 8
call :run_one 2048 4
call :run_one 4096 2
call :run_one 8192 1

echo.
echo ===== STAGE-B FRONTIER SWEEP COMPLETE - %GPU_LABEL% =====
pause
exit /b 0

:run_one
set "ROWS=%~1"
set "WIDTH=%~2"
set "GAPMINER_CRT_DEVICE_WAVE_WIDTH=%WIDTH%"
if exist "%~dp0stats.csv" del /q "%~dp0stats.csv"
echo.
echo ===== TEST START ^| %GPU_LABEL% ^| rows %ROWS% ^| wave %WIDTH% ^| %RUN_SECONDS%s =====
start "" /b "%~dp0gapminer-stage-b.exe" -o http://127.0.0.1 -p 31397 -u "%RPC_USER%" -x "%RPC_PASS%" --shift 512 --mode gpu --crt "%~dp0crt-22m-512s.txt" --gpu-uuid "%GPU_UUID%" --gpu-dev 0 --crt-batch-rows %ROWS% -e -j 2 --stats-csv
if errorlevel 1 exit /b 3
timeout /t %RUN_SECONDS% /nobreak >nul
taskkill /f /im gapminer-stage-b.exe >nul 2>nul
timeout /t 2 /nobreak >nul
if exist "%~dp0stats.csv" move /y "%~dp0stats.csv" "%~dp0results\stats-frontier-rows-%ROWS%-wave-%WIDTH%.csv" >nul
echo ===== TEST END ^| rows %ROWS% ^| wave %WIDTH% =====
exit /b 0
