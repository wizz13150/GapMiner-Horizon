@echo off
setlocal
cd /d "%~dp0"
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" > vcvars-stdout.txt 2> vcvars-stderr.txt
if errorlevel 1 exit /b 80
set "CUDA_BIN=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin\nvcc.exe"
set "E03D_ROOT=C:\Gapcoin\stage\E03D-C4-4A75D842"
"%CUDA_BIN%" -std=c++17 -O3 -arch=sm_86 --split-compile 0 -I "%E03D_ROOT%\cgbn\include" -I "%E03D_ROOT%\gmp\include" -Xcompiler "/EHsc /O2 /W4 /WX /wd4244 /wd4146" -Xptxas=-v e03c3-open-boundary-persistent-loop.cu "%E03D_ROOT%\gmp\lib\gmp.lib" -o e03c3-open-boundary-persistent-loop.exe 1> nvcc-stdout.txt 2> nvcc-stderr.txt
exit /b %ERRORLEVEL%
