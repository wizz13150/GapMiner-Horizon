@echo off
set "GAPMINER_R4_AUTOSTART=1"
set "GAPMINER_R4_ENGINE=gpu"
set "GAPMINER_R4_GPU_UUID=GPU-9b4a9af7-c0e9-a061-212b-9d31188a24ac"
set "GAPMINER_R4_AUTOSTART_AUX_GPU_UUID=GPU-33f44d5c-91e4-6ab6-1e45-8c93135fd265"
set "GAPMINER_R4_RPC_CONFIG=C:\Users\wizz\AppData\Roaming\Gapcoin\gapcoin.conf"
set "QT_FORCE_STDERR_LOGGING=1"
cd /d "%~dp0"
"%~dp0GapMiner-Horizon.exe" > "%~dp0autostart-diagnostic.log" 2>&1
exit /b %errorlevel%
