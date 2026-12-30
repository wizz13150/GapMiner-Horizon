@echo off
setlocal
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" > cgbn-vcvars-stdout.txt 2> cgbn-vcvars-stderr.txt
if errorlevel 1 exit /b 80
"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin\nvcc.exe" -std=c++17 -O3 -arch=sm_86 --split-compile 0 -I "cgbn\include" -I "gmp\include" -Xcompiler "/EHsc /O2 /WX" -Xptxas=-v e03d-cgbn-full-corpus-control.cu "gmp\lib\gmp.lib" -o e03d-cgbn-full-corpus-control.exe 1> cgbn-nvcc-stdout.txt 2> cgbn-nvcc-stderr.txt
exit /b %errorlevel%
