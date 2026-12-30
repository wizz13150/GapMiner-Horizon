@echo off
setlocal EnableExtensions

set "REPO=%~dp0.."
for %%I in ("%REPO%") do set "REPO=%%~fI"
set "FRONTIER=C:\Gapcoin\Gapcoin-Frontier\research\fsgs-g0\frontier-highbit-segmented-v1"
set "VCVARS=C:\PROGRA~2\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
set "GMP=%REPO%\.deps\gmp-msvc-6.3.0-2"
set "OUT=%REPO%\build\gpu-crt-v11-probe-replay-v1"

if not exist "%VCVARS%" (
  echo Missing MSVC environment: %VCVARS% 1>&2
  exit /b 2
)
if not exist "%FRONTIER%\m19_adaptive_prime_net.h" (
  echo Missing pinned V11 headers: %FRONTIER% 1>&2
  exit /b 2
)
if not exist "%GMP%\include\gmp.h" (
  echo Missing pinned GMP headers: %GMP% 1>&2
  exit /b 2
)
if not exist "%OUT%" mkdir "%OUT%"
if not exist "%OUT%\obj" mkdir "%OUT%\obj"

call "%VCVARS%"
if errorlevel 1 exit /b %errorlevel%

cl /nologo /std:c++17 /O2 /EHsc /W4 /permissive- /Brepro /D_CRT_SECURE_NO_WARNINGS ^
  /I"%GMP%\include" /I"%FRONTIER%" ^
  "%REPO%\tools\gpu-crt-v11-probe-replay.cpp" ^
  "%REPO%\src\gpu\plugin\v2\GpuExecutorLoader.cpp" ^
  "%REPO%\src\gpu\plugin\v2\GpuJobBuilder.cpp" ^
  /Fo"%OUT%\obj/" /Fe"%OUT%\gpu-crt-v11-probe-replay.exe" ^
  /link /Brepro /LIBPATH:"%GMP%\lib" gmp.lib bcrypt.lib
if errorlevel 1 exit /b %errorlevel%

copy /y "%GMP%\bin\libgmp-10.dll" "%OUT%\libgmp-10.dll" >nul
if errorlevel 1 exit /b %errorlevel%

echo Built %OUT%\gpu-crt-v11-probe-replay.exe
exit /b 0
