$ErrorActionPreference='Stop';$ProgressPreference='SilentlyContinue'
if($env:COMPUTERNAME-ine 'WIZZ'){throw 'WIZZ only'}
$root='C:\Gapcoin\stage\ASTRA-CROSSCOIN-X105-GAP-ANIMATIONS-20260914-v1';$prior='C:\Gapcoin\stage\ASTRA-CROSSCOIN-X007-20260913-v1'
$source=$prior+'\ui-source\src\qt\frontier';$build=$prior+'\ui-build-b';$backup=$root+'\build-before-v2'
if(Test-Path $backup){throw 'Build already attempted; reconcile'}
$m=Get-Content ($root+'\source-v2.json') -Raw|ConvertFrom-Json
foreach($f in $m.files){if((Get-FileHash (Join-Path $root $f.name)).Hash-ne $f.sha){throw 'Input pin'};$target=Join-Path $source $f.target;if($f.base){if((Get-FileHash $target).Hash-ne $f.base){throw ('Base pin '+$f.target)}}elseif(Test-Path $target){throw 'New header already exists'}}
$env:PATH='C:\Gapcoin\toolchain\msys64\ucrt64\bin;C:\Gapcoin\stage\Horizon-ANCHOR2-E2E-20260824-v1;'+$env:PATH
$inc='C:\Gapcoin\toolchain\msys64\ucrt64\include\qt6';$lib='C:\Gapcoin\toolchain\msys64\ucrt64\lib'
New-Item -ItemType Directory -Path $backup|Out-Null
foreach($f in $m.files){$target=Join-Path $source $f.target;if($f.base){Copy-Item -LiteralPath $target -Destination (Join-Path $backup $f.name)};Copy-Item -LiteralPath (Join-Path $root $f.name) -Destination $target}
$exe=$build+'\bin\GapMiner-Horizon.exe';Copy-Item -LiteralPath $exe -Destination ($backup+'\GapMiner-Horizon.exe')
$cmake='C:\Users\wizz\AppData\Local\Programs\Python\Python310\Scripts\cmake.exe'
$p=Start-Process $cmake -ArgumentList @('--build',$build,'--target','frontier-client-p0','--parallel','2') -WorkingDirectory $prior -WindowStyle Hidden -PassThru -RedirectStandardOutput ($root+'\build.stdout.log') -RedirectStandardError ($root+'\build.stderr.log');[void]$p.Handle
if(!$p.WaitForExit(600000)){throw 'Build pending; no duplicate'};if($p.ExitCode-ne 0){throw 'UI build failed'}
$out=$root+'\GapMiner-CurrentUI-X105-v2.exe';Copy-Item -LiteralPath $exe -Destination $out
$r=@{status='BUILT_NOT_PROMOTED';sha256=(Get-FileHash $out).Hash;finished_utc=[DateTime]::UtcNow.ToString('o');codec_test='Inherited X042B observed-clock exact/tamper PASS'}
[IO.File]::WriteAllText(($root+'\build-result-v2.json'),($r|ConvertTo-Json -Compress),[Text.UTF8Encoding]::new($false));$r|ConvertTo-Json -Compress
