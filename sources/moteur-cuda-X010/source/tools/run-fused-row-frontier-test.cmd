@echo off
setlocal EnableExtensions DisableDelayedExpansion

set "GAPMINER_CRT_BITMAP_ROW_FRONTIER=1"
set "GAPMINER_CRT_BITMAP_EPOCH_WAVES=4"
set "GAPMINER_GPU_CRT_STABLE_TIP_EPOCH=1"

call "%~dp0run-continuous-gpu.cmd" %*
exit /b %ERRORLEVEL%
