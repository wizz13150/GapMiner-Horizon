@echo off
setlocal EnableExtensions

if "%~1"=="" (
  echo usage: %~nx0 PHASE 1>&2
  exit /b 64
)

set "PHASE=%~1"
set "CUDA_ROOT=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8"
set "VS_ROOT=C:\Program Files\Microsoft Visual Studio\2022\Community"
set "SDK_ROOT=C:/Program Files (x86)/Windows Kits/10/"
set "BASE=e03d-fixed-base-rns-tensor-c3b-bench"

call "%VS_ROOT%\VC\Auxiliary\Build\vcvars64.bat" > "phase-%PHASE%-vcvars-stdout.txt" 2> "phase-%PHASE%-vcvars-stderr.txt"
if errorlevel 1 exit /b 80
if not exist keep mkdir keep

if /I "%PHASE%"=="a1-host-preprocess" goto phase_a1
if /I "%PHASE%"=="a2-cudafe-host" goto phase_a2
if /I "%PHASE%"=="a3-device-preprocess" goto phase_a3
if /I "%PHASE%"=="b-cicc" goto phase_b
if /I "%PHASE%"=="c1-ptxas" goto phase_c1
if /I "%PHASE%"=="c2-fatbinary" goto phase_c2
if /I "%PHASE%"=="d-host-object" goto phase_d
if /I "%PHASE%"=="e1-nvlink" goto phase_e1
if /I "%PHASE%"=="e2-dlink-fatbinary" goto phase_e2
if /I "%PHASE%"=="e3-dlink-object" goto phase_e3
if /I "%PHASE%"=="e4-final-link" goto phase_e4

echo unknown phase: %PHASE% 1>&2
exit /b 65

:phase_a1
cl.exe /std:c++17 > "keep/%BASE%.cpp4.ii" -D__CUDA_ARCH_LIST__=860 -D__NV_LEGACY_LAUNCH -nologo -E -TP -EHsc -D__CUDACC__ -D__NVCC__ /EHsc /O2 /WX -O2 "-I%CUDA_ROOT%\include" -D__CUDACC_VER_MAJOR__=12 -D__CUDACC_VER_MINOR__=8 -D__CUDACC_VER_BUILD__=61 -D__CUDA_API_VER_MAJOR__=12 -D__CUDA_API_VER_MINOR__=8 -D__NVCC_DIAG_PRAGMA_SUPPORT__=1 -D__CUDACC_DEVICE_ATOMIC_BUILTINS__=1 -FI "cuda_runtime.h" "%BASE%.cu" 2> "phase-%PHASE%-stderr.txt"
exit /b %errorlevel%

:phase_a2
"%CUDA_ROOT%\bin\cudafe++.exe" --ms_c++17 --microsoft_version=1944 --msvc_target_version=1944 --compiler_bindir "C:/Program Files/Microsoft Visual Studio/2022/Community/VC/Tools/MSVC/14.44.35207/bin/HostX64/x64/../../../../../../.." --sdk_dir "%SDK_ROOT%" --display_error_number --orig_src_file_name "%BASE%.cu" --orig_src_path_name "%CD%\%BASE%.cu" --allow_managed --m64 --parse_templates --gen_c_file_name "keep/%BASE%.cudafe1.cpp" --stub_file_name "%BASE%.cudafe1.stub.c" --gen_module_id_file --module_id_file_name "keep/%BASE%.module_id" "keep/%BASE%.cpp4.ii" > "phase-%PHASE%-stdout.txt" 2> "phase-%PHASE%-stderr.txt"
exit /b %errorlevel%

:phase_a3
cl.exe /std:c++17 > "keep/%BASE%.cpp1.ii" -D__CUDA_ARCH__=860 -D__CUDA_ARCH_LIST__=860 -D__NV_LEGACY_LAUNCH -nologo -E -TP -DCUDA_DOUBLE_MATH_FUNCTIONS -EHsc -D__CUDACC__ -D__NVCC__ /EHsc /O2 /WX -O2 "-I%CUDA_ROOT%\include" -D__CUDACC_VER_MAJOR__=12 -D__CUDACC_VER_MINOR__=8 -D__CUDACC_VER_BUILD__=61 -D__CUDA_API_VER_MAJOR__=12 -D__CUDA_API_VER_MINOR__=8 -D__NVCC_DIAG_PRAGMA_SUPPORT__=1 -D__CUDACC_DEVICE_ATOMIC_BUILTINS__=1 -FI "cuda_runtime.h" "%BASE%.cu" 2> "phase-%PHASE%-stderr.txt"
exit /b %errorlevel%

:phase_b
"%CUDA_ROOT%\nvvm\bin\cicc.exe" --ms_c++17 --microsoft_version=1944 --msvc_target_version=1944 --compiler_bindir "C:/Program Files/Microsoft Visual Studio/2022/Community/VC/Tools/MSVC/14.44.35207/bin/HostX64/x64/../../../../../../.." --sdk_dir "%SDK_ROOT%" --display_error_number --orig_src_file_name "%BASE%.cu" --orig_src_path_name "%CD%\%BASE%.cu" --allow_managed -arch compute_86 -m64 --no-version-ident -ftz=0 -prec_div=1 -prec_sqrt=1 -fmad=1 --include_file_name "%BASE%.fatbin.c" -tused --module_id_file_name "keep/%BASE%.module_id" --gen_c_file_name "keep/%BASE%.cudafe1.c" --stub_file_name "keep/%BASE%.cudafe1.stub.c" --gen_device_file_name "keep/%BASE%.cudafe1.gpu" "keep/%BASE%.cpp1.ii" -o "keep/%BASE%.ptx" > "phase-%PHASE%-stdout.txt" 2> "phase-%PHASE%-stderr.txt"
exit /b %errorlevel%

:phase_c1
"%CUDA_ROOT%\bin\ptxas.exe" -arch=sm_86 -m64 -v "keep/%BASE%.ptx" -o "keep/%BASE%.sm_86.cubin" > "phase-%PHASE%-stdout.txt" 2> "phase-%PHASE%-stderr.txt"
exit /b %errorlevel%

:phase_c2
"%CUDA_ROOT%\bin\fatbinary.exe" --create="keep/%BASE%.fatbin" -64 --cmdline="-v " --cicc-cmdline="-ftz=0 -prec_div=1 -prec_sqrt=1 -fmad=1 " "--image3=kind=elf,sm=86,file=keep/%BASE%.sm_86.cubin" "--image3=kind=ptx,sm=86,file=keep/%BASE%.ptx" --embedded-fatbin="keep/%BASE%.fatbin.c" > "phase-%PHASE%-stdout.txt" 2> "phase-%PHASE%-stderr.txt"
exit /b %errorlevel%

:phase_d
cl.exe /std:c++17 -Fo"keep/%BASE%.obj" -D__CUDA_ARCH__=860 -D__CUDA_ARCH_LIST__=860 -D__NV_LEGACY_LAUNCH -nologo -c -TP -DCUDA_DOUBLE_MATH_FUNCTIONS -EHsc /EHsc /O2 /WX -O2 "-I%CUDA_ROOT%\include" "%CD%\keep\%BASE%.cudafe1.cpp" > "phase-%PHASE%-stdout.txt" 2> "phase-%PHASE%-stderr.txt"
exit /b %errorlevel%

:phase_e1
"%CUDA_ROOT%\bin\nvlink.exe" -optf "keep/%BASE%_dlink.sm_86.cubin.optf" > "phase-%PHASE%-stdout.txt" 2> "phase-%PHASE%-stderr.txt"
exit /b %errorlevel%

:phase_e2
"%CUDA_ROOT%\bin\fatbinary.exe" --create="keep/%BASE%_dlink.fatbin" -64 --cmdline="-v " --cicc-cmdline="-ftz=0 -prec_div=1 -prec_sqrt=1 -fmad=1 " -link "--image3=kind=elf,sm=86,file=keep/%BASE%_dlink.sm_86.cubin" --embedded-fatbin="keep/%BASE%_dlink.fatbin.c" > "phase-%PHASE%-stdout.txt" 2> "phase-%PHASE%-stderr.txt"
exit /b %errorlevel%

:phase_e3
cl.exe /std:c++17 -Fo"keep/%BASE%_dlink.obj" -D__CUDA_ARCH_LIST__=860 -D__NV_LEGACY_LAUNCH -nologo -c -TP -EHsc -DFATBINFILE="\"keep/%BASE%_dlink.fatbin.c\"" -DREGISTERLINKBINARYFILE="\"keep/%BASE%_dlink.reg.c\"" -I. -D__NV_EXTRA_INITIALIZATION= -D__NV_EXTRA_FINALIZATION= -D__CUDA_INCLUDE_COMPILER_INTERNAL_HEADERS__ /EHsc /O2 /WX -O2 "-I%CUDA_ROOT%\include" -D__CUDACC_VER_MAJOR__=12 -D__CUDACC_VER_MINOR__=8 -D__CUDACC_VER_BUILD__=61 -D__CUDA_API_VER_MAJOR__=12 -D__CUDA_API_VER_MINOR__=8 -D__NVCC_DIAG_PRAGMA_SUPPORT__=1 -D__CUDACC_DEVICE_ATOMIC_BUILTINS__=1 "%CUDA_ROOT%\bin\crt\link.stub" > "phase-%PHASE%-stdout.txt" 2> "phase-%PHASE%-stderr.txt"
exit /b %errorlevel%

:phase_e4
cl.exe -Fe"%BASE%.exe" -D__CUDA_ARCH_LIST__=860 -D__NV_LEGACY_LAUNCH -nologo /EHsc /O2 /WX -O2 "%CD%\keep\%BASE%_dlink.obj" "%CD%\keep\%BASE%.obj" -link -INCREMENTAL:NO "/LIBPATH:%CUDA_ROOT%\lib\x64" cudadevrt.lib cudart_static.lib > "phase-%PHASE%-stdout.txt" 2> "phase-%PHASE%-stderr.txt"
exit /b %errorlevel%
