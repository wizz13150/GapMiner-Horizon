# GapMiner Horizon X105 (Gapcoin, reseau officiel) : lanceur portable.
# Memes reglages et memes controles que launch-current-gapcoin-golden.ps1 du 14 septembre 2026 (dossier origine).
# Ouvrir l'exe sans ce lanceur laisse les accelerations eteintes : environ 25 000 paires/s au lieu de 147 000 sur une RTX 3090.
param([switch]$Mine,[string]$Conf="$env:APPDATA\Gapcoin\gapcoin.conf",[string]$Gpu='')
$ErrorActionPreference='Stop'; $ProgressPreference='SilentlyContinue'
$app=Join-Path $PSScriptRoot 'app'; $log=Join-Path $PSScriptRoot 'journaux'; [void](New-Item -ItemType Directory -Force $log)
$ui=Join-Path $app 'GapMiner-Horizon.exe'; $engine=Join-Path $app 'miner\gapminer.exe'; $cuda=Join-Path $app 'miner\gapminer-cuda.dll'; $crt=Join-Path $app 'crt\M22\crt-22m-s512-73p-768-f25.txt'
$engine2=Join-Path $app 'miner-all-shifts\gapminer.exe'; $cuda2=Join-Path $app 'miner-all-shifts\gapminer-cuda.dll' # tous les shifts, de 14 a 1024
$engine3=Join-Path $app 'miner-cascade\x091\gapminer.exe'; $cuda3=Join-Path $app 'miner-cascade\x091\gapminer-cuda.dll' # la cascade : 20 % des lignes testees
$r=[ordered]@{status='DEMARRAGE';started_utc=[DateTime]::UtcNow.ToString('o')}
function Save { [IO.File]::WriteAllText((Join-Path $log 'etat.json'),($r|ConvertTo-Json -Depth 5),(New-Object Text.UTF8Encoding $false)) }
function Dire($t){ Add-Type -AssemblyName System.Windows.Forms; [void][Windows.Forms.MessageBox]::Show($t,'GapMiner Horizon') }
function OpenMap($name,$size){ try{ $m=[IO.MemoryMappedFiles.MemoryMappedFile]::OpenExisting($name); return @{map=$m;view=$m.CreateViewAccessor(0,$size)} }catch{ return $null } }
function Close-Maps { foreach($v in @($script:g1,$script:g4,$script:x010)){ if($v){ $v.view.Dispose(); $v.map.Dispose() } }; $script:g1=$null; $script:g4=$null; $script:x010=$null }
$pins=@{$engine='816F1B8C43135B788E6EA26CDB91DFDB33F895B655CB577EE600B90481101733';$cuda='8D8230EA8FF5EE26E574F76282525C7D06892D8CB6B88D09A15D5E6F6F55B000';$crt='EDB8BEB6CC6B347B6A62820858482915623A5CCE6D55A2BB7024C38AEBA0574E';$engine2='95F34FEE22442256CAC31744AAE0B4F2409695D567765417BE55D3B88864CB49';$cuda2='8AAD88CEA5ED4858B483B258DAE8585AD1B1FB67FA7C2B269C32001777D85C53'}
$pins[$engine3]='9B6A9D5E2EFC865C6288CC1B9F43535E58A662F0ED6CF3BA16BBD9061CE33424'; $pins[$cuda3]='05CBC38C18F5A770CE71EA428EF08BF037E9F1CB2CD0D46C66AB530E54F9FCF1'
foreach($f in $pins.Keys){ if(-not(Test-Path -LiteralPath $f) -or (Get-FileHash -LiteralPath $f).Hash -ne $pins[$f]){ $r.status='FICHIER_MODIFIE'; $r.error=$f; Save; Dire "Fichier absent ou modifie :`n$f"; exit 2 } }
if(Get-Process | Where-Object { $_.ProcessName -match '^GapMiner-(Horizon|CurrentUI)' }){ Dire 'GapMiner est deja ouvert.'; exit 3 }
# Carte : celle demandee, sinon une RTX 3090, sinon la premiere carte NVIDIA.
$cards=@(); try{ $cards=@(& nvidia-smi --query-gpu=uuid,name --format=csv,noheader 2>$null) | Where-Object { $_ -match '^GPU-' } }catch{}
$pick=@($cards | Where-Object { $Gpu -and $_.StartsWith($Gpu) })+@($cards | Where-Object { $_ -match '3090' })+@($cards) | Select-Object -First 1
$uuid=if($pick){ ($pick -split ',')[0].Trim() }else{ '' }; $r.carte=[string]$pick; $r.conf_trouvee=(Test-Path -LiteralPath $Conf)
$e=@{
 QT_QPA_PLATFORM='windows';QT_QPA_PLATFORM_PLUGIN_PATH="$app\platforms";QT_PLUGIN_PATH=$app
 GAPMINER_GRACEFUL_STOP_EVENT='';GAPMINER_CROSSCOIN_TEST='';GAPMINER_NATIVE_STOP_QA_MS='';GAPMINER_NATIVE_STOP_QA_CLOSE=''
 GAPMINER_CRT_SIEVE_DEFAULT_PRIMES='50000000';GAPMINER_ASTRA_STARTUP_FAST='1';GAPMINER_ASTRA_STARTUP_TRACE_DIR=$log
 GAPMINER_R4_RPC_CONFIG=$Conf;GAPMINER_R4_ENGINE='gpu-crt';GAPMINER_R4_GPU_UUID=$uuid;GAPMINER_R4_AUTOSTART=$(if($Mine -and $uuid){'1'}else{'0'});GAPMINER_R4_AUTOSTART_AUX_GPU_UUID=''
 GAPMINER_CRT_ASTRA_GECC_G1='0';HORIZON_CRT_SIEVE_PRIMES_GPU_UUID=$uuid;HORIZON_CRT_SIEVE_PRIMES='50000000'
 HORIZON_CRT_SPARSE_MACRO_ROWS_GPU_UUID=$uuid;HORIZON_CRT_SPARSE_MACRO_ROWS='512';HORIZON_CRT_SPARSE_TPI4_GPU_UUID=$uuid;HORIZON_CRT_SPARSE_TPI4='0'
 HORIZON_CRT_SPARSE_QUEUE_THREADS_GPU_UUID=$uuid;HORIZON_CRT_SPARSE_QUEUE_THREADS='64'
 GAPMINER_CRT_SPARSE_W5_DIRECT_SOURCE='1';GAPMINER_CRT_SPARSE_DENSE_TPI4='1';GAPMINER_CRT_SPARSE_DENSE_QUEUE='0';GAPMINER_CRT_SPARSE_DENSE_ACTIVE_COMPACT='1'
 GAPMINER_CRT_SPARSE_DENSE_WAVE_WIDTH='8';GAPMINER_CRT_SPARSE_DENSE_WAVE_WIDTH_AUTO='0';GAPMINER_CRT_SPARSE_DENSE_TAIL_WAVE_WIDTH='8';GAPMINER_CRT_BATCH_ROWS_FORCE='24576'
 GAPMINER_CRT_INCREMENTAL_REBIND='1';GAPMINER_X036_MODE='0';GAPMINER_X034_SHADOW_BATCHES='0';GAPMINER_X034_CAPTURE='0'
 CUDA_DEVICE_ORDER='PCI_BUS_ID';CUDA_VISIBLE_DEVICES=$uuid
 HORIZON_RIECOIN_STATE_ROOT=(Join-Path $log 'riecoin');HORIZON_RIECOIN_QA_SPACE=$(if($Mine){'0'}else{'1'});HORIZON_RIECOIN_EXTERNAL_DIAGNOSTICS=(Join-Path $log 'interface.json');HORIZON_QA_ANIMATION_PAIR='0' }
foreach($n in 'GAPMINER_SHIM_CRT','GAPMINER_SHIM_SHIFT','GAPMINER_SHIM_SEARCH_MERIT'){ [Environment]::SetEnvironmentVariable($n,$null,'Process') } # le choix se fait dans l'onglet 02
foreach($n in 'GAPMINER_CRT_SPARSE_DENSE_ROW_QUEUE','GAPMINER_CRT_SPARSE_DENSE_ROLLING_COMPACT','GAPMINER_GPU_CRT_CERTIFIED_ENDPOINT_PAIRS','GAPMINER_GPU_CRT_ANCHORED_ENDPOINT_FALLBACK','GAPMINER_CRT_ENDPOINT_FIRST_REPAIR','GAPMINER_CRT_ENDPOINT_FIRST_TRACE','GAPMINER_CRT_SPARSE_RANK_QUEUE','GAPMINER_CRT_SPARSE_BINARY_EXPONENT','GAPMINER_CRT_PACER_PROBES','GAPMINER_CRT_SPARSE_MACRO_SIEVE_CACHE','GAPMINER_CRT_PACER_SPARSE_TAIL_CALENDAR','GAPMINER_CRT_PACER_SORTED_TAIL_TAPE','GAPMINER_CRT_CAUSAL_TRACE','GAPMINER_CRT_HOST_EXACT_MICROBATCH','GAPMINER_GPU_CRT_INFLIGHT_CONTEXTS','GAPMINER_GPU_CRT_NONCE_LANES','GAPMINER_CRT_SINGLE_ANCHOR_DYNAMIC_TAIL','GAPMINER_CRT_ROTATING_ANCHOR_DYNAMIC_TAIL','GAPMINER_CRT_SINGLE_ANCHOR_DIRECT_TRUNK','GAPMINER_CRT_DEVICE_WAVEFRONT'){ [Environment]::SetEnvironmentVariable($n,$null,'Process') }
foreach($k in $e.Keys){ [Environment]::SetEnvironmentVariable($k,$(if($e[$k] -eq ''){$null}else{$e[$k]}),'Process') }
$env:PATH="$app\miner;$app;$env:PATH"
$p=Start-Process $ui -ArgumentList '--legacy-r4' -WorkingDirectory $app -PassThru; [void]$p.Handle
$r.interface=$p.Id; $r.status='OUVERT'; Save
$script:g1=$null; $script:g4=$null; $script:x010=$null; $casc=$false; $worker=$null; $phase='IDLE'; $deadline=[DateTime]::UtcNow
try{
 while(-not $p.WaitForExit(500)){
  $c=@(Get-CimInstance Win32_Process -Filter "ParentProcessId=$($p.Id)" | Where-Object { $_.ExecutablePath -eq $engine -or $_.ExecutablePath -eq $engine3 })
  if($c.Count -gt 1){ throw 'Deux moteurs ouverts sur la carte' }
  if(-not $c.Count){ if($worker){ Close-Maps; $worker=$null; $phase='IDLE'; $r.status='OUVERT'; $r.moteur=$null; Save }; continue }
  if($worker -ne $c[0].ProcessId){ Close-Maps; $worker=$c[0].ProcessId; $casc=($c[0].ExecutablePath -eq $engine3); $phase='MAPPING'; $deadline=[DateTime]::UtcNow.AddSeconds(75); $r.moteur=$worker; $r.status='CONTROLE_CRIBLE'; Save }
  if(-not $g1){ $script:g1=OpenMap "Local\GapMiner.AstraG1.$worker" 32 }
  if(-not $g4){ $script:g4=OpenMap "Local\GapMiner.AstraG4T.$worker" 64 }
  if(-not $g1 -or -not $g4){ if([DateTime]::UtcNow -gt $deadline){ throw 'Commandes du moteur introuvables' }; continue }
  if($g1.view.ReadInt32(4) -ne 0 -or $g4.view.ReadInt32(4) -ne 0){ throw 'Le controle exact du moteur a signale un ecart' }
  $g4.view.Write(40,[int]0)
  if($phase -eq 'MAPPING'){ $g1.view.Write(0,[int]0); $g4.view.Write(0,[int]0); $g4.view.Write(44,[int]2); $phase='S6_SHADOW'; $deadline=[DateTime]::UtcNow.AddSeconds(90) }
  if($phase -eq 'S6_SHADOW' -and $g4.view.ReadInt64(56) -ge 98304 -and $g4.view.ReadInt64(24) -gt 0){ $g4.view.Write(44,[int]1); $g4.view.Write(0,[int]0); $g1.view.Write(0,[int]2); $phase='DENSE_SHADOW'; $r.status='CONTROLE_DENSE'; $deadline=[DateTime]::UtcNow.AddSeconds(120); Save }
  if($phase -eq 'DENSE_SHADOW' -and $g1.view.ReadInt64(8) -ge 50000 -and -not $casc){ $g1.view.Write(0,[int]1); $phase='ACTIVE'; $r.status='ACCELERATIONS_ACTIVES'; $r.active_utc=[DateTime]::UtcNow.ToString('o'); Save }
  # Cascade (moteur X091, tri apres le crible profond) : meme suite de controles que le 1er octobre 2026, avec l'etape G2 en plus.
  if($phase -eq 'DENSE_SHADOW' -and $g1.view.ReadInt64(8) -ge 50000 -and $casc){ $g1.view.Write(0,[int]0); $g4.view.Write(0,[int]2); $phase='G2_SHADOW'; $deadline=[DateTime]::UtcNow.AddSeconds(120); $r.status='CONTROLE_CASCADE'; Save }
  if($phase -eq 'G2_SHADOW' -and $g4.view.ReadInt64(8) -ge 24576 -and $g4.view.ReadInt64(32) -gt 0){
   $m=[IO.MemoryMappedFiles.MemoryMappedFile]::CreateOrOpen("Local\GapMiner.CrosscoinX010.$worker",40); $script:x010=@{map=$m;view=$m.CreateViewAccessor(0,40)}
   $x010.view.Write(0,[int]1); $g4.view.Write(0,[int]1); $g1.view.Write(0,[int]1); $phase='ACTIVE'; $r.status='CASCADE_ACTIVE'; $r.active_utc=[DateTime]::UtcNow.ToString('o'); Save }
  if($phase -eq 'ACTIVE'){ if($g1.view.ReadInt32(0) -ne 1 -or $g4.view.ReadInt32(0) -ne $(if($casc){1}else{0}) -or $g4.view.ReadInt32(44) -ne 1){ throw 'Mode change de l exterieur' } }
  elseif([DateTime]::UtcNow -gt $deadline){ throw "Controle trop long : $phase" }
 }
 $r.status='FERME'; $r.exit_code=$p.ExitCode
}catch{
 $r.status='ERREUR'; $r.error=$_.Exception.Message
 if($g1){ $g1.view.Write(0,[int]0) }; if($g4){ $g4.view.Write(0,[int]0); $g4.view.Write(44,[int]0) }
 Save; Dire "Les accelerations sont coupees : $($r.error)`nLe mineur continue, mais lentement."
 while(-not $p.WaitForExit(1000)){}
}finally{
 # La fenetre est fermee (meme figee et fermee de force) : le moteur ne doit jamais continuer seul.
 Get-CimInstance Win32_Process -Filter "Name='gapminer.exe'" | Where-Object { $_.ParentProcessId -eq $p.Id -and ($_.ExecutablePath -eq $engine -or $_.ExecutablePath -eq $engine3) } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
 Close-Maps; $r.finished_utc=[DateTime]::UtcNow.ToString('o'); Save }
