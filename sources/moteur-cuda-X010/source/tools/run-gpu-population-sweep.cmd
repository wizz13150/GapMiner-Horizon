@echo off
setlocal EnableExtensions DisableDelayedExpansion

if "%~1"=="" (
  echo ERROR: missing GPU UUID
  exit /b 2
)

set "GPU_UUID=%~1"
set "GPU_LABEL=%~2"
set "RUN_SECONDS=%~3"
set "ROW_SET=%~4"
if not defined GPU_LABEL set "GPU_LABEL=%GPU_UUID%"
if not defined RUN_SECONDS set "RUN_SECONDS=60"
if not defined ROW_SET set "ROW_SET=32 64 128 256"

title GapMiner CUDA population sweep - %GPU_LABEL% - shift 512 merit 22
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

for %%R in (%ROW_SET%) do call :run_one %%R

echo.
echo ===== POPULATION SWEEP COMPLETE - %GPU_LABEL% =====
pause
exit /b 0

:run_one
set "ROWS=%~1"
if exist "%~dp0stats.csv" del /q "%~dp0stats.csv"
echo.
echo ===== TEST START ^| %GPU_LABEL% ^| CRT rows/batch %ROWS% ^| %RUN_SECONDS%s =====
start "" /b "%~dp0gapminer-population.exe" -o http://127.0.0.1 -p 31397 -u "%RPC_USER%" -x "%RPC_PASS%" --shift 512 --mode gpu --crt "%~dp0crt-22m-512s.txt" --gpu-uuid "%GPU_UUID%" --gpu-dev 0 --crt-batch-rows %ROWS% -e -j 2 --stats-csv
set "START_EXIT=%ERRORLEVEL%"
if not "%START_EXIT%"=="0" (
  echo ERROR: miner launch failed with exit %START_EXIT%
  exit /b %START_EXIT%
)

powershell.exe -NoProfile -NonInteractive -Command "Start-Sleep -Seconds %RUN_SECONDS%"
taskkill /f /im gapminer-population.exe >nul 2>nul
set "EXIT_CODE=0"
for /l %%W in (1,1,20) do if exist "%~dp0stats.csv" (
  powershell.exe -NoProfile -NonInteractive -Command "Start-Sleep -Milliseconds 100"
)
if exist "%~dp0stats.csv" move /y "%~dp0stats.csv" "%~dp0results\stats-rows-%ROWS%.csv" >nul
echo ===== TEST END ^| rows/batch %ROWS% ^| exit %EXIT_CODE% =====
exit /b 0
