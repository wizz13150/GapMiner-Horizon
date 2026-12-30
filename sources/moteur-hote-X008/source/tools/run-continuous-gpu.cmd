@echo off
setlocal EnableExtensions DisableDelayedExpansion

if "%~1"=="" (
  echo ERROR: missing GPU UUID
  exit /b 2
)

set "GPU_UUID=%~1"
set "GPU_LABEL=%~2"
if not defined GPU_LABEL set "GPU_LABEL=%GPU_UUID%"
set "MINER_SHIFT=512"
if defined GAPMINER_SHIFT set "MINER_SHIFT=%GAPMINER_SHIFT%"
set "CRT_MERIT=22"
if defined GAPMINER_CRT_MERIT set "CRT_MERIT=%GAPMINER_CRT_MERIT%"
set "CRT_FILE=%~dp0crt-22m-512s.txt"
if defined GAPMINER_CRT_FILE set "CRT_FILE=%GAPMINER_CRT_FILE%"
set "CRT_BATCH_ARGS="
if defined GAPMINER_CRT_BATCH_ROWS set "CRT_BATCH_ARGS=--crt-batch-rows %GAPMINER_CRT_BATCH_ROWS%"

title GapMiner continuous - %GPU_LABEL% - shift %MINER_SHIFT% merit %CRT_MERIT%
cd /d "%~dp0"
set "GAPMINER_RESULT_JOURNAL=%~dp0gapminer-results.jsonl"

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

if not exist "%~dp0logs" mkdir "%~dp0logs"

:restart
for /f %%T in ('powershell.exe -NoProfile -Command "Get-Date -Format yyyyMMdd-HHmmss"') do set "STAMP=%%T"
if exist "%~dp0stats.csv" move /y "%~dp0stats.csv" "%~dp0logs\stats-%STAMP%.csv" >nul
echo [%date% %time%] START %GPU_LABEL% %GPU_UUID%>>"%~dp0logs\events.log"
echo.
echo ===== CONTINUOUS GPU MINING ^| %GPU_LABEL% ^| shift %MINER_SHIFT% ^| merit geometry %CRT_MERIT% =====

"%~dp0gapminer.exe" -o http://127.0.0.1 -p 31397 -u "%RPC_USER%" -x "%RPC_PASS%" --shift %MINER_SHIFT% --mode gpu --crt "%CRT_FILE%" --gpu-uuid "%GPU_UUID%" --gpu-dev 0 %CRT_BATCH_ARGS% -e -j 2 --stats-csv

set "EXIT_CODE=%ERRORLEVEL%"
echo [%date% %time%] EXIT %EXIT_CODE% %GPU_LABEL%>>"%~dp0logs\events.log"
echo Miner exited with code %EXIT_CODE%; restarting in 5 seconds.
timeout /t 5 /nobreak >nul
goto restart
