$ErrorActionPreference='Stop';$ProgressPreference='SilentlyContinue'
if([Environment]::MachineName -ine 'WIZZ'){throw 'Native compilation WIZZ only'}
$root='C:\Gapcoin\stage\ASTRA-CROSSCOIN-X010-20260913-v1';$base='C:\Gapcoin\stage\ASTRA-CROSSCOIN-X006-20260913-v1\source'
if((Test-Path ($root+'\source')) -or (Test-Path ($root+'\build'))){throw 'Candidate exists; inspect, do not replay'}
$m=Get-Content -LiteralPath ($root+'\source.json') -Raw|ConvertFrom-Json
if((Get-FileHash ($base+'\src\gpu\cuda\CudaCrtPipeline.cu')).Hash-ne '3854A6355BB1B566FC414952C61CB529948C932A3AD21CDB04E1AF1B27D64A25'){throw 'X006 frozen pipeline changed'}
if((Get-FileHash ($base+'\src\gpu\cuda\AstraGroupRefillG4.cuh')).Hash-ne $m.base_group_sha -or (Get-FileHash ($base+'\src\gpu\cuda\AstraResidentG2.cuh')).Hash-ne $m.base_resident_sha){throw 'Incumbent group path changed'}
foreach($f in $m.files){if((Get-FileHash ($root+'\'+$f.name)).Hash-ne $f.sha256){throw 'Overlay pin'}}
Copy-Item -LiteralPath $base -Destination ($root+'\source') -Recurse
foreach($f in $m.files){Copy-Item -LiteralPath ($root+'\'+$f.name) -Destination ($root+'\source\src\gpu\cuda\'+$f.name) -Force}
$cuda='C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8'
$cmake='C:\Users\wizz\AppData\Local\Programs\Python\Python310\Scripts\cmake.exe'
$gmp='C:\Gapcoin\GapMiner-Unified\source-current\.deps\gmp-msvc-6.3.0-2'
$configure=@('-S',($root+'\source'),'-B',($root+'\build'),'-G','Visual Studio 17 2022','-A','x64','-T',('cuda='+$cuda),('-DCMAKE_CUDA_COMPILER:FILEPATH='+$cuda+'\bin\nvcc.exe'),'-DGAPMINER_CUDA_ARCHITECTURES:STRING=86','-DGAPMINER_CUDA_PTX_MIN_CC:STRING=86',('-DGMP_ROOT:PATH='+$gmp),('-DGMP_RUNTIME_DLL:FILEPATH='+$gmp+'\bin\libgmp-10.dll'),'-DGAPMINER_CUDA_WIZZ_S512_ONLY:BOOL=ON','-DGAPMINER_CUDA_NATIVE_CIOS_CANDIDATE:BOOL=OFF')
& $cmake @configure *> ($root+'\configure.log');if($LASTEXITCODE-ne 0){throw 'X010 configure failed'}
& $cmake --build ($root+'\build') --config Release --target gapminer-cuda --parallel 2 *> ($root+'\build.log');if($LASTEXITCODE-ne 0){throw 'X010 build failed'}
$dll=$root+'\build\bin\Release\gapminer-cuda.dll'
[pscustomobject]@{status='BUILD_ONLY';dll=$dll;sha256=(Get-FileHash $dll).Hash}|ConvertTo-Json -Compress
