@echo off
setlocal
cd /d "%~dp0"
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" 1> build-vcvars-stdout.txt 2> build-vcvars-stderr.txt
if errorlevel 1 exit /b 80
"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin\nvcc.exe" -std=c++17 -O3 -arch=sm_86 --split-compile 0 -I "cgbn\include" -I "gmp\include" -Xcompiler "/EHsc /O2 /WX" -Xptxas=-v barrett_domb_768_square_bench.cu "gmp\lib\gmp.lib" -o barrett_domb_768_square_bench.exe 1> build-nvcc-stdout.txt 2> build-ptxas-stderr.txt
if errorlevel 1 exit /b %errorlevel%
"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin\cuobjdump.exe" --dump-resource-usage barrett_domb_768_square_bench.exe 1> build-resource-usage.txt 2> build-resource-usage-stderr.txt
if errorlevel 1 exit /b %errorlevel%
"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin\cuobjdump.exe" --dump-sass barrett_domb_768_square_bench.exe 1> build-sass.txt 2> build-sass-stderr.txt
exit /b %errorlevel%
