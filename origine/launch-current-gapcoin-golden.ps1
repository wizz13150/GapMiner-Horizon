param([switch]$MineGapcoin,[string]$OwnerTask='GapMiner-Horizon-ANCHOR2-E2E-20260824-v1')
$ErrorActionPreference='Stop';$ProgressPreference='SilentlyContinue'
$root='C:\Gapcoin\stage\ASTRA-CROSSCOIN-X013-GOLDEN-20260913-v1'
$gold='C:\Gapcoin\stage\Horizon-ANCHOR2-E2E-20260824-v1'
$ui=$gold+'\GapMiner-CurrentUI-Golden-Crosscoin-X105-v40.exe';$engine=$gold+'\miner\gapminer.exe'
$uuid='GPU-9b4a9af7-c0e9-a061-212b-9d31188a24ac'
function Check($p,$sha){if((Get-FileHash -LiteralPath $p).Hash-ne $sha){throw ('Pin mismatch '+$p)}}
function Small($p){if((Get-Item -LiteralPath $p).Length-gt 32768){throw 'Metadata bound'};Get-Content -LiteralPath $p -Raw|ConvertFrom-Json}
function Identity($p){$f=Get-Process -Id $p.Id;if(!$f.Path){throw 'Fresh process identity'};@{pid=$f.Id;path=$f.Path;born=$f.StartTime.ToFileTimeUtc()}}
function Hardware{$a=@(& nvidia-smi --query-gpu=uuid,pci.bus_id --format=csv,noheader);if($LASTEXITCODE-ne 0-or $a.Count-ne 1-or $a[0]-notmatch '^GPU-9b4a9af7-c0e9-a061-212b-9d31188a24ac, 00000000:03:00.0$'){throw 'Single3090 profile identity'}}
function OpenMap($name,$size){try{$m=[IO.MemoryMappedFiles.MemoryMappedFile]::OpenExisting($name);return @{map=$m;view=$m.CreateViewAccessor(0,$size)}}catch{return $null}}
if([Environment]::MachineName-ine 'WIZZ'){throw 'WIZZ only'}
Check $ui 'E1A6B262D7CB391FBD1B94F714535A556429A028B01287E72E3DA2C23F4F38CC'
Check $engine '816F1B8C43135B788E6EA26CDB91DFDB33F895B655CB577EE600B90481101733'
Check ($gold+'\miner\gapminer-cuda.dll') '8D8230EA8FF5EE26E574F76282525C7D06892D8CB6B88D09A15D5E6F6F55B000'
$envSource='C:\Gapcoin\stage\Horizon-ANCHOR2-E2E-20260824-v1\golden-gapcoin-environment-X105.ps1'
Check $envSource 'C58DE4C8CA31E9BC2CEF3AC091BBF5BAD61C4507BEB931261026ED5C8EDA0EEE';. $envSource
Check 'C:\Gapcoin\stage\Horizon-ANCHOR2-E2E-20260824-v1\profiles\crt-22m-s512-73p-768-f25.txt' 'EDB8BEB6CC6B347B6A62820858482915623A5CCE6D55A2BB7024C38AEBA0574E'
if(@(Get-CimInstance Win32_Process|Where-Object {$_.ExecutablePath-eq $ui-or $_.Name-in @('GapMiner-CurrentUI-Golden-Crosscoin-X010-v33.exe','GapMiner-CurrentUI-Golden-Astra-SieveS6-v32.exe','GapMiner-CurrentUI-Golden-Astra-SieveS3-v32.exe')}).Count){throw 'Existing UI; no duplicate launch'}
if($MineGapcoin){Hardware;if(@(Get-CimInstance Win32_Process -Filter "Name='gapminer.exe' OR Name='riecoin-network-backend.exe' OR Name='astra-riecoin-r322-production.exe'").Count){throw 'GPU already reserved'}}
Set-X010Environment $gold ''
$env:GAPMINER_SHIM_CRT=$gold+'\profiles\crt-22m-s512-73p-768-f25.txt'
# X038 closed ABC-CBA: same supported configuration, initial/tail8 together.
$env:GAPMINER_CRT_SPARSE_DENSE_WAVE_WIDTH='8';$env:GAPMINER_CRT_SPARSE_DENSE_TAIL_WAVE_WIDTH='8'
$env:GAPMINER_X036_MODE='0';$env:GAPMINER_X034_SHADOW_BATCHES='0';$env:GAPMINER_X034_CAPTURE='0'
$env:PATH='C:\Gapcoin\toolchain\msys64\ucrt64\bin;'+$gold+'\miner;'+$gold+';'+$env:PATH
$env:GAPMINER_CROSSCOIN_TEST='';$env:GAPMINER_NATIVE_STOP_QA_MS='';$env:GAPMINER_NATIVE_STOP_QA_CLOSE='';$env:GAPMINER_GRACEFUL_STOP_EVENT=''
$env:GAPMINER_ASTRA_STARTUP_TRACE_DIR=$root;$env:GAPMINER_R4_AUTOSTART=$(if($MineGapcoin){'1'}else{'0'})
$env:HORIZON_RIECOIN_STATE_ROOT=$gold+'\state\riecoin'
$env:HORIZON_RIECOIN_QA_SPACE=$(if($MineGapcoin){'0'}else{'1'})
$env:HORIZON_RIECOIN_EXTERNAL_DIAGNOSTICS=$root+'\current-ui-observer.json'
$env:HORIZON_QA_ANIMATION_PAIR='0'
$launchArgs=@('--legacy-r4')
if(!(Test-Path ($PSScriptRoot+'\promoted-live-X105.png'))){$launchArgs+=@('--screenshot',($PSScriptRoot+'\promoted-live-X105.png'),'--qa-state-json',($PSScriptRoot+'\promoted-live-X105.json'),'--qa-capture-delay-ms','10000')}
$p=Start-Process $ui -ArgumentList $launchArgs -WorkingDirectory $gold -WindowStyle Normal -PassThru -RedirectStandardOutput ($PSScriptRoot+'\golden-ui-X105.stdout.log') -RedirectStandardError ($PSScriptRoot+'\golden-ui-X105.stderr.log');[void]$p.Handle;$uiId=Identity $p
$r=@{schema='crosscoin-x013-golden-owner-v1';request='R-20260913-033';status='UI_RUNNING';ui=$uiId;controller_pid=$PID;profile='X038-W8 promoted / X010 dense SoS + S6 / X040 Gap journal repair';wave_width=8;owner_task=$OwnerTask;owner_script=$PSCommandPath;owner_sha=(Get-FileHash -LiteralPath $PSCommandPath).Hash;ui_sha='E1A6B262D7CB391FBD1B94F714535A556429A028B01287E72E3DA2C23F4F38CC';host_sha='816F1B8C43135B788E6EA26CDB91DFDB33F895B655CB577EE600B90481101733';cuda_sha='8D8230EA8FF5EE26E574F76282525C7D06892D8CB6B88D09A15D5E6F6F55B000';autostart_gap=[bool]$MineGapcoin;started_utc=[DateTime]::UtcNow.ToString('o')}
function Save{$tmp=$root+'\golden-owner.tmp';[IO.File]::WriteAllText($tmp,($r|ConvertTo-Json -Depth 6 -Compress),[Text.UTF8Encoding]::new($false));$dest=$root+'\golden-owner.json';if(Test-Path $dest){[IO.File]::Replace($tmp,$dest,[NullString]::Value)}else{[IO.File]::Move($tmp,$dest)}};Save
$worker=$null;$g1=$null;$g4=$null;$phase='IDLE';$deadline=[DateTime]::UtcNow
try{
 while(!$p.WaitForExit(500)){
  $children=@(Get-CimInstance Win32_Process -Filter ('ParentProcessId='+$uiId.pid)|Where-Object {$_.ExecutablePath-eq $engine-and $_.CommandLine-match [regex]::Escape($uuid)})
  if($children.Count-gt 1){throw 'Duplicate owned GPU child'}
  if(!$children.Count){
   if($worker){foreach($v in @($g1,$g4)){if($v){$v.view.Dispose();$v.map.Dispose()}};$g1=$null;$g4=$null;$worker=$null;$phase='IDLE';$r.status='UI_RUNNING';$r.worker=$null;Save};continue
  }
  $fresh=Identity (Get-Process -Id $children[0].ProcessId)
  if(!$worker){Hardware;Check $engine $r.host_sha;Check ($gold+'\miner\gapminer-cuda.dll') $r.cuda_sha;$worker=$fresh;$r.worker=$worker;$phase='MAPPING';$deadline=[DateTime]::UtcNow.AddSeconds(75);$r.status='QUALIFYING_S6';Save}
  if($fresh.pid-ne $worker.pid-or $fresh.born-ne $worker.born){throw 'GPU ownership changed without a closed boundary'}
  if(!$g1){$g1=OpenMap ('Local\GapMiner.AstraG1.'+$worker.pid) 32}
  if(!$g4){$g4=OpenMap ('Local\GapMiner.AstraG4T.'+$worker.pid) 64}
  if(!$g1-or !$g4){if([DateTime]::UtcNow-gt $deadline){throw 'Native control mappings unavailable'};continue}
  if($g1.view.ReadInt32(4)-ne 0-or $g4.view.ReadInt32(4)-ne 0){$r.fault=@{phase=$phase;g1=$g1.view.ReadInt32(4);g4=$g4.view.ReadInt32(4);s6_rows=$g4.view.ReadInt64(56)};Save;throw 'Native exactness fault latched; no reset or force kill'}
  $g4.view.Write(40,[int]0) # No software thermal/power policy modification.
  if($phase-eq 'MAPPING'){$g1.view.Write(0,[int]0);$g4.view.Write(0,[int]0);$g4.view.Write(44,[int]2);$phase='S6_SHADOW';$deadline=[DateTime]::UtcNow.AddSeconds(90)}
  if($phase-eq 'S6_SHADOW'-and $g4.view.ReadInt64(56)-ge 98304-and $g4.view.ReadInt64(24)-gt 0){
   $r.s6_shadow=@{rows=$g4.view.ReadInt64(56);sieve_rows=$g4.view.ReadInt64(56);independent_complete_bitmap=$true;unused_g4_shadow=$false};$g4.view.Write(44,[int]1);$g4.view.Write(0,[int]0);$g1.view.Write(0,[int]2);$phase='DENSE_SHADOW';$r.status='QUALIFYING_DENSE';$deadline=[DateTime]::UtcNow.AddSeconds(120);Save
  }
  if($phase-eq 'DENSE_SHADOW'-and $g1.view.ReadInt64(8)-ge 50000){$r.dense_shadow_slots=$g1.view.ReadInt64(8);$g1.view.Write(0,[int]1);$phase='ACTIVE';$r.status='DENSE_S6_ACTIVE';$r.qualified_utc=[DateTime]::UtcNow.ToString('o');Save}
  if($phase-eq 'ACTIVE'){
   if($g1.view.ReadInt32(0)-ne 1-or $g4.view.ReadInt32(0)-ne 0-or $g4.view.ReadInt32(44)-ne 1){throw 'Qualified mode changed externally'}
  }elseif([DateTime]::UtcNow-gt $deadline){throw ('Qualification timeout '+$phase)}
 }
 $r.status='UI_EXITED';$r.exit_code=$p.ExitCode
}catch{
 $r.status='PROFILE_FAULT';$r.error=$_.Exception.Message
 if($g4){$r.g4_snapshot=@{mode=$g4.view.ReadInt32(0);fault=$g4.view.ReadInt32(4);shadow_rows=$g4.view.ReadInt64(8);candidate_calls=$g4.view.ReadInt64(16);reference_calls=$g4.view.ReadInt64(24);shadow_prp=$g4.view.ReadInt64(32);sieve_mode=$g4.view.ReadInt32(44);sieve_rows=$g4.view.ReadInt64(56)}}
 # Only our authenticated maps. Never reset a fault or resurrect the old S3
 # launcher. The native implementation itself refuses publication on fault.
 if($g1){$g1.view.Write(0,[int]0)}
 if($g4){$g4.view.Write(0,[int]0);$g4.view.Write(44,[int]0)}
 $r.fallback='Complete reference modes requested; exactness faults remain latched';Save
 # Preserve UI lifetime after an explicit, visible receipt; no auto restart.
 while(!$p.WaitForExit(1000)){}
}finally{foreach($v in @($g1,$g4)){if($v){$v.view.Dispose();$v.map.Dispose()}};$r.finished_utc=[DateTime]::UtcNow.ToString('o');Save}
