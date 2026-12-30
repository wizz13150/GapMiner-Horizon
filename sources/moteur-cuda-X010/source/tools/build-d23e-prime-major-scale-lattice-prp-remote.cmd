@echo off
setlocal
cd /d "%~dp0"

rem D18e is standalone and default-off.  This script only builds the new
rem falsifier; it never launches WIZZ, Horizon, golden, or a remote process.
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" > d23e-vcvars-stdout.txt 2> d23e-vcvars-stderr.txt
if errorlevel 1 exit /b 80

set "CUDA_BIN=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin\nvcc.exe"
set "E03D_ROOT=C:\Gapcoin\stage\E03D-C4-4A75D842"
"%CUDA_BIN%" -std=c++17 -O3 -arch=sm_86 --split-compile 0 -I "%E03D_ROOT%\cgbn\include" -I "%E03D_ROOT%\gmp\include" -Xcompiler "/EHsc /O2 /W4 /WX /wd4244 /wd4146 /wd4189 /wd4267 /wd4458 /wd4505" -Xptxas=-v d23e-prime-major-scale-lattice-prp.cu "%E03D_ROOT%\gmp\lib\gmp.lib" -o d23e-prime-major-scale-lattice-prp.exe 1> d23e-nvcc-stdout.txt 2> d23e-nvcc-stderr.txt
exit /b %errorlevel%
