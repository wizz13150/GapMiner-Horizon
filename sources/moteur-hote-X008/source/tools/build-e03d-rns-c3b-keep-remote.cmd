@echo off
setlocal
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" > vcvars-stdout.txt 2> vcvars-stderr.txt
if errorlevel 1 exit /b 80
if not exist keep mkdir keep
"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin\nvcc.exe" -std=c++17 -O3 -arch=sm_86 --keep --keep-dir keep -c -Xcompiler "/EHsc /O2 /WX" -Xptxas=-v e03d-fixed-base-rns-tensor-c3b-bench.cu -o e03d-fixed-base-rns-tensor-c3b-bench.obj 1> nvcc-stdout.txt 2> nvcc-stderr.txt
exit /b %errorlevel%
