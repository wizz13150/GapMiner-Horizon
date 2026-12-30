$ErrorActionPreference='Stop';$ProgressPreference='SilentlyContinue'
if([Environment]::MachineName -ine 'WIZZ'){throw 'Native builds WIZZ only'}
$root='C:\Gapcoin\stage\ASTRA-CROSSCOIN-X008-20260913-v1'
$base='C:\Gapcoin\stage\ASTRA-CROSSCOIN-X006-20260913-v1\source';$source=$root+'\source'
$gold='C:\Gapcoin\stage\Horizon-ANCHOR2-E2E-20260824-v1'
$tc='C:\Gapcoin\toolchain\msys64\ucrt64\bin'
if((Test-Path $source) -or (Test-Path ($root+'\host-build'))){throw 'Build already exists; inspect, do not replay'}
$m=Get-Content -Raw -LiteralPath ($root+'\host-source.json')|ConvertFrom-Json
if((Get-FileHash ($base+'\src\main.cpp')).Hash -ne $m.base_main_sha256 -or (Get-FileHash ($base+'\Makefile')).Hash -ne $m.base_make_sha256){throw 'Frozen baseline changed'}
foreach($f in $m.files){if((Get-FileHash ($root+'\'+$f.name)).Hash -ne $f.sha256){throw ('Source changed '+$f.name)}}
Copy-Item -LiteralPath $base -Destination $source -Recurse
foreach($name in @('main.cpp','GracefulStopEvent.h')){Copy-Item -LiteralPath ($root+'\'+$name) -Destination ($source+'\src\'+$name) -Force}
Copy-Item -LiteralPath ($root+'\HostCMakeLists.txt') -Destination ($root+'\CMakeLists.txt')
$env:PATH=$tc+';'+$gold+';'+$env:PATH
$cmake='C:\Users\wizz\AppData\Local\Programs\Python\Python310\Scripts\cmake.exe'
$ninja='C:\Gapcoin\stage\ASTRA-RIECOIN-SIDECAR-A11-20260906-v1\ui-a24\ninja.exe'
if((Get-FileHash $ninja).Hash -ne '6DB3D9E4443835FE40D4B1425A0A13012AE810C449F74BA5CB059E6CA16DF4F0'){throw 'Ninja pin'}
& $cmake -S $root -B ($root+'\host-build') -G Ninja ('-DCMAKE_MAKE_PROGRAM='+$ninja) ('-DCMAKE_C_COMPILER='+$tc+'\gcc.exe') ('-DCMAKE_CXX_COMPILER='+$tc+'\g++.exe') -DCMAKE_BUILD_TYPE=Release *> ($root+'\host-configure.log')
if($LASTEXITCODE -ne 0){throw 'Host configure failed'}
& $cmake --build ($root+'\host-build') --parallel 2 *> ($root+'\host-build.log')
if($LASTEXITCODE -ne 0){throw 'Host build failed'}
Get-FileHash -LiteralPath ($root+'\host-build\bin\gapminer.exe')|Select-Object Path,Hash|ConvertTo-Json -Compress
