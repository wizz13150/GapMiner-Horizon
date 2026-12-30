[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string] $RemoteHost,

    [Parameter(Mandatory = $true)]
    [string] $RemoteUser,

    [Parameter(Mandatory = $true)]
    [string] $IdentityFile,

    [Parameter(Mandatory = $true)]
    [string] $LocalPath,

    [string] $ComputeProfilesPath = '',

    [ValidateRange(200, 5000)]
    [int] $SampleMilliseconds = 250,

    [ValidateRange(200, 30000)]
    [int] $ReconnectDelayMilliseconds = 750
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$utf8NoBom = [Text.UTF8Encoding]::new($false)

$identity = [IO.Path]::GetFullPath($IdentityFile)
$target = [IO.Path]::GetFullPath($LocalPath)
if (-not (Test-Path -LiteralPath $identity -PathType Leaf)) {
    throw "SSH identity file does not exist: $identity"
}
$targetDirectory = Split-Path -Parent $target
if (-not (Test-Path -LiteralPath $targetDirectory -PathType Container)) {
    [void](New-Item -ItemType Directory -Path $targetDirectory)
}
$logPath = "$target.relay.log"
$sshErrorPath = "$target.ssh.stderr.log"
$ssh = (Get-Command ssh.exe -ErrorAction Stop).Source
$scp = (Get-Command scp.exe -ErrorAction Stop).Source
$computeProfiles = @{}
if (-not [string]::IsNullOrWhiteSpace($ComputeProfilesPath)) {
    $profilePath = [IO.Path]::GetFullPath($ComputeProfilesPath)
    if (-not (Test-Path -LiteralPath $profilePath -PathType Leaf)) {
        throw "Compute profile file does not exist: $profilePath"
    }
    $profileDocument = Get-Content -LiteralPath $profilePath -Raw | ConvertFrom-Json
    if ([string]$profileDocument.schema -ne 'gapcoin-frontier-compute-profiles-v1') {
        throw "Compute profile schema is unsupported: $profilePath"
    }
    foreach ($profile in @($profileDocument.profiles)) {
        $deviceId = [string]$profile.device_id
        if ([string]::IsNullOrWhiteSpace($deviceId) -or $computeProfiles.ContainsKey($deviceId)) {
            throw "Compute profile device_id is empty or duplicated: $deviceId"
        }
        $computeProfiles[$deviceId] = $profile
    }
}

function Write-RelayLog([string] $Message)
{
    [IO.File]::AppendAllText(
        $logPath,
        ('{0:o} {1}{2}' -f [DateTime]::UtcNow, $Message, [Environment]::NewLine),
        $utf8NoBom)
}

# The sampler executes on the compute host.  It reports one CPU card per
# physical processor socket and one GPU card per nvidia-smi device.  Every
# absent field remains JSON null; the dashboard never substitutes a value.
$remoteProgram = @'
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
$culture = [Globalization.CultureInfo]::InvariantCulture
$styles = [Globalization.NumberStyles]::Float
$sequence = [int64]0
$requestedSampleMilliseconds = [int]__SAMPLE_MILLISECONDS__
$adaptiveSampleMilliseconds = $requestedSampleMilliseconds
$samplerProcess = [Diagnostics.Process]::GetCurrentProcess()
$logicalProcessorCount = [Math]::Max(1, [Environment]::ProcessorCount)
$healthySampleCount = 0
$previousIterationUtc = $null
$gpuPollEverySamples = [Math]::Max(1, [int][Math]::Round(1000.0 / $requestedSampleMilliseconds))
$gpuCache = @()

# Slow WMI inventory is paid once, never in the sampling loop.
$processorInventory = @(Get-CimInstance Win32_Processor | Sort-Object DeviceID)
$operatingSystem = Get-CimInstance Win32_OperatingSystem
$memoryTotal = [int64]$operatingSystem.TotalVisibleMemorySize * 1024
$cpuSamplers = [Collections.Generic.List[object]]::new()
for ($socketIndex = 0; $socketIndex -lt $processorInventory.Count; ++$socketIndex) {
    $processor = $processorInventory[$socketIndex]
    $counter = $null
    try {
        $counter = [Diagnostics.PerformanceCounter]::new(
            'Processor Information',
            '% Processor Utility',
            ('{0},_Total' -f $socketIndex),
            $true)
        [void]$counter.NextValue()
    }
    catch {
        if ($null -ne $counter) { $counter.Dispose() }
        $counter = $null
    }
    $cpuSamplers.Add([pscustomobject]@{
        DeviceId = 'CPU-' + [string]$processor.DeviceID
        Name = ([string]$processor.Name).Trim()
        Counter = $counter
    })
}
$availableMemoryCounter = $null
try {
    $availableMemoryCounter = [Diagnostics.PerformanceCounter]::new(
        'Memory', 'Available Bytes', $true)
    [void]$availableMemoryCounter.NextValue()
}
catch {
    if ($null -ne $availableMemoryCounter) { $availableMemoryCounter.Dispose() }
    $availableMemoryCounter = $null
}
# PerformanceCounter requires two samples; this is an initialization cost only.
Start-Sleep -Milliseconds 250

function Parse-Number([string] $Text)
{
    if ([string]::IsNullOrWhiteSpace($Text) -or $Text.Trim() -eq 'N/A') { return $null }
    $number = 0.0
    if ([double]::TryParse($Text.Trim(), $styles, $culture, [ref] $number)) { return $number }
    return $null
}

function Parse-BoolReason([string] $Text)
{
    if ([string]::IsNullOrWhiteSpace($Text)) { return $null }
    switch ($Text.Trim().ToLowerInvariant()) {
        'active' { return $true }
        'not active' { return $false }
        'inactive' { return $false }
        'n/a' { return $null }
        'not supported' { return $null }
        default { return $null }
    }
}

function Convert-GpuFields([string[]] $Fields, [bool] $IncludeThrottleReasons)
{
    $expectedCount = if ($IncludeThrottleReasons) { 17 } else { 9 }
    if ($Fields.Count -ne $expectedCount) { return $null }

    $memoryUsedMiB = Parse-Number $Fields[5]
    $memoryTotalMiB = Parse-Number $Fields[6]
    $throttleReasons = [ordered]@{}
    $throttleAvailable = $false
    $throttleDetail = 'NVML clocks_event_reasons unavailable; status is UNKNOWN'
    if ($IncludeThrottleReasons) {
        $throttleReasons = [ordered]@{
            sw_power_cap = Parse-BoolReason $Fields[9]
            sw_thermal_slowdown = Parse-BoolReason $Fields[10]
            hw_thermal_slowdown = Parse-BoolReason $Fields[11]
            hw_slowdown = Parse-BoolReason $Fields[12]
            hw_power_brake_slowdown = Parse-BoolReason $Fields[13]
            applications_clocks_setting = Parse-BoolReason $Fields[14]
            display_clock_setting = Parse-BoolReason $Fields[15]
            sync_boost = Parse-BoolReason $Fields[16]
        }
        $throttleAvailable = $true
        foreach ($reason in $throttleReasons.Values) {
            if ($null -eq $reason) { $throttleAvailable = $false; break }
        }
        $throttleDetail = if ($throttleAvailable) {
            'NVML clocks_event_reasons'
        } else {
            'NVML clocks_event_reasons incomplete or unsupported'
        }
    }

    return [ordered]@{
        device_id = [string]$Fields[1]
        kind = 'GPU'
        name = [string]$Fields[2]
        utilization_pct = Parse-Number $Fields[3]
        memory_utilization_pct = Parse-Number $Fields[4]
        memory_used_bytes = if ($null -eq $memoryUsedMiB) { '' } else { [string][int64]($memoryUsedMiB * 1048576.0) }
        memory_total_bytes = if ($null -eq $memoryTotalMiB) { '' } else { [string][int64]($memoryTotalMiB * 1048576.0) }
        power_w = Parse-Number $Fields[7]
        temperature_c = Parse-Number $Fields[8]
        throttle = [ordered]@{
            telemetry_available = $throttleAvailable
            reasons = $throttleReasons
            detail = $throttleDetail
        }
    }
}

while ($true) {
    $iterationStartedUtc = [DateTime]::UtcNow
    $observedIntervalMilliseconds = if ($null -eq $previousIterationUtc) {
        $null
    }
    else {
        ($iterationStartedUtc - $previousIterationUtc).TotalMilliseconds
    }
    $previousIterationUtc = $iterationStartedUtc
    $iteration = [Diagnostics.Stopwatch]::StartNew()
    $samplerProcess.Refresh()
    $cpuBeforeMilliseconds = $samplerProcess.TotalProcessorTime.TotalMilliseconds
    try {
        $devices = [Collections.Generic.List[object]]::new()
        $memoryAvailable = if ($null -eq $availableMemoryCounter) {
            $null
        }
        else {
            try { [int64]$availableMemoryCounter.NextValue() } catch { $null }
        }
        $memoryUsed = if ($null -eq $memoryAvailable) {
            $null
        }
        else {
            [Math]::Max([int64]0, $memoryTotal - $memoryAvailable)
        }
        $memoryUtilization = if ($memoryTotal -gt 0) {
            if ($null -eq $memoryUsed) { $null }
            else { 100.0 * [double]$memoryUsed / [double]$memoryTotal }
        } else { $null }
        foreach ($cpuSampler in $cpuSamplers) {
            $cpuUtilization = if ($null -eq $cpuSampler.Counter) {
                $null
            }
            else {
                try {
                    [Math]::Max(0.0, [Math]::Min(100.0, [double]$cpuSampler.Counter.NextValue()))
                }
                catch { $null }
            }
            $devices.Add([ordered]@{
                device_id = [string]$cpuSampler.DeviceId
                kind = 'CPU'
                name = [string]$cpuSampler.Name
                utilization_pct = $cpuUtilization
                memory_utilization_pct = $memoryUtilization
                memory_used_bytes = if ($null -eq $memoryUsed) { '' } else { [string]$memoryUsed }
                memory_total_bytes = [string]$memoryTotal
                power_w = $null
                temperature_c = $null
                throttle = [ordered]@{
                    telemetry_available = $false
                    reasons = [ordered]@{}
                    detail = 'Windows CPU throttle cause is not authoritatively exposed by this sampler'
                }
            })
        }

        # nvidia-smi startup costs roughly half a sampling period on Windows.
        # Poll it once per second and reuse only the last physical GPU sample;
        # CPU counters and the emitted resource heartbeat remain true 250 ms
        # samples.  GPU compute rates come from the separate producer relay.
        if ($gpuCache.Count -eq 0 -or ($sequence % $gpuPollEverySamples) -eq 0) {
            $nextGpuCache = @()
            $gpuLines = @(& nvidia-smi.exe `
                --query-gpu=index,uuid,name,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw,temperature.gpu,clocks_event_reasons.sw_power_cap,clocks_event_reasons.sw_thermal_slowdown,clocks_event_reasons.hw_thermal_slowdown,clocks_event_reasons.hw_slowdown,clocks_event_reasons.hw_power_brake_slowdown,clocks_event_reasons.applications_clocks_setting,clocks_event_reasons.display_clock_setting,clocks_event_reasons.sync_boost `
                --format=csv,noheader,nounits 2>$null)
            $extendedDevices = @()
            $extendedComplete = $gpuLines.Count -gt 0
            foreach ($line in $gpuLines) {
                $fields = @($line -split ',\s*')
                $device = Convert-GpuFields $fields $true
                if ($null -eq $device) { $extendedComplete = $false; break }
                $extendedDevices += $device
            }
            if ($extendedComplete -and $extendedDevices.Count -gt 0) {
                $nextGpuCache = @($extendedDevices)
            } else {
                # Some driver/NVML combinations do not expose every reason
                # column.  Preserve GPU cards and all ordinary telemetry by
                # falling back to an authoritative UNKNOWN throttle state;
                # never turn an unsupported reason query into NONE or drop the
                # device from the dashboard.
                $basicGpuLines = @(& nvidia-smi.exe `
                    --query-gpu=index,uuid,name,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw,temperature.gpu `
                    --format=csv,noheader,nounits 2>$null)
                $basicComplete = $basicGpuLines.Count -gt 0
                $basicDevices = @()
                foreach ($line in $basicGpuLines) {
                    $fields = @($line -split ',\s*')
                    $device = Convert-GpuFields $fields $false
                    if ($null -eq $device) { $basicComplete = $false; break }
                    $basicDevices += $device
                }
                if ($basicComplete) { $nextGpuCache = @($basicDevices) }
            }
            if ($nextGpuCache.Count -gt 0) {
                $gpuCache = @($nextGpuCache)
            } elseif ($gpuCache.Count -gt 0) {
                # Do not republish an old authoritative reason as if it were
                # current.  Preserve the card's last ordinary metrics only
                # while failing the throttle contract closed to UNKNOWN.
                foreach ($cachedGpu in $gpuCache) {
                    $cachedGpu.throttle = [ordered]@{
                        telemetry_available = $false
                        reasons = [ordered]@{}
                        detail = 'NVML GPU telemetry query failed; throttle status is UNKNOWN'
                    }
                }
            }
        }
        foreach ($gpuDevice in $gpuCache) { $devices.Add($gpuDevice) }

        $samplerProcess.Refresh()
        $collectWallMilliseconds = [Math]::Max(1.0, $iteration.Elapsed.TotalMilliseconds)
        $selfCpuMilliseconds = [Math]::Max(
            0.0,
            $samplerProcess.TotalProcessorTime.TotalMilliseconds - $cpuBeforeMilliseconds)
        $selfCpuPercentHost = 100.0 * $selfCpuMilliseconds /
            ($collectWallMilliseconds * $logicalProcessorCount)
        $overloaded = $collectWallMilliseconds -gt $requestedSampleMilliseconds
        $adaptiveSampleMilliseconds = $requestedSampleMilliseconds

        ++$sequence
        $record = [ordered]@{
            schema = 'gapcoin-frontier-resource-telemetry-v1'
            sequence = $sequence
            observed_utc = [DateTime]::UtcNow.ToString('o')
            host = $env:COMPUTERNAME
            sampler = [ordered]@{
                requested_interval_ms = $requestedSampleMilliseconds
                effective_interval_ms = $adaptiveSampleMilliseconds
                observed_interval_ms = if ($null -eq $observedIntervalMilliseconds) { $null } else { [Math]::Round($observedIntervalMilliseconds, 3) }
                collect_wall_ms = [Math]::Round($collectWallMilliseconds, 3)
                self_cpu_pct_host = [Math]::Round($selfCpuPercentHost, 3)
                backoff_active = $false
                gpu_poll_every_samples = $gpuPollEverySamples
            }
            devices = $devices
        }
        [Console]::Out.WriteLine(($record | ConvertTo-Json -Depth 5 -Compress))
        [Console]::Out.Flush()
    }
    catch {
        # A failed physical sample is omitted.  Staleness in the UI is the
        # authoritative signal; no zero-valued replacement record is emitted.
        $adaptiveSampleMilliseconds = [Math]::Max(500, $requestedSampleMilliseconds)
        $healthySampleCount = 0
    }
    $iteration.Stop()
    $remainingMilliseconds = [int][Math]::Max(
        0.0,
        [Math]::Ceiling($adaptiveSampleMilliseconds - $iteration.Elapsed.TotalMilliseconds))
    if ($remainingMilliseconds -gt 0) {
        Start-Sleep -Milliseconds $remainingMilliseconds
    }
}
'@
$remoteProgram = $remoteProgram.Replace('__SAMPLE_MILLISECONDS__', [string]$SampleMilliseconds)
$programBytes = $utf8NoBom.GetBytes($remoteProgram)
$programHasher = [Security.Cryptography.SHA256]::Create()
try {
    $programHash = ([BitConverter]::ToString(
        $programHasher.ComputeHash($programBytes))).Replace('-', '').ToLowerInvariant()
}
finally {
    $programHasher.Dispose()
}
$remoteSamplerName = "frontier-resource-sampler-$($programHash.Substring(0, 16)).ps1"
$localSamplerPath = "$target.$remoteSamplerName"
if (-not (Test-Path -LiteralPath $localSamplerPath -PathType Leaf)) {
    [IO.File]::WriteAllBytes($localSamplerPath, $programBytes)
}
elseif ((Get-FileHash -LiteralPath $localSamplerPath -Algorithm SHA256).Hash.ToLowerInvariant() -ne $programHash) {
    throw "Local staged sampler hash mismatch: $localSamplerPath"
}
$scpArguments = @(
    '-i', $identity,
    '-o', 'BatchMode=yes',
    $localSamplerPath,
    "$RemoteUser@$RemoteHost`:$remoteSamplerName"
)
& $scp @scpArguments 2>> $sshErrorPath
if ($LASTEXITCODE -ne 0) {
    throw "Remote sampler staging failed with scp exit $LASTEXITCODE"
}

Write-RelayLog "Resource relay starting: $RemoteUser@$RemoteHost -> $target."
while ($true) {
    $arguments = @(
        '-i', $identity,
        '-o', 'BatchMode=yes',
        '-o', 'ServerAliveInterval=5',
        '-o', 'ServerAliveCountMax=3',
        "$RemoteUser@$RemoteHost",
        'powershell.exe', '-NoLogo', '-NoProfile', '-NonInteractive',
        '-File', $remoteSamplerName
    )
    Write-RelayLog 'SSH resource stream connecting.'
    try {
        # The sampler name is content-addressed. Its full source is staged once
        # because Windows' native command line cannot carry this program.
        & $ssh @arguments 2>> $sshErrorPath | ForEach-Object {
            $line = [string]$_
            if ([string]::IsNullOrWhiteSpace($line)) { return }
            try {
                $record = $line | ConvertFrom-Json
                if ([string]$record.schema -ne 'gapcoin-frontier-resource-telemetry-v1' -or
                    [int64]$record.sequence -lt 1 -or
                    @($record.devices).Count -lt 1) {
                    throw 'resource record contract rejected'
                }
                [void][DateTime]::Parse([string]$record.observed_utc,
                                        [Globalization.CultureInfo]::InvariantCulture,
                                        [Globalization.DateTimeStyles]::RoundtripKind)
                foreach ($device in @($record.devices)) {
                    $deviceId = [string]$device.device_id
                    if (-not $computeProfiles.ContainsKey($deviceId)) { continue }
                    $profile = $computeProfiles[$deviceId]
                    $device | Add-Member -NotePropertyName compute_profile -NotePropertyValue ([string]$profile.compute_profile) -Force
                    $device | Add-Member -NotePropertyName compute_shift -NotePropertyValue $profile.compute_shift -Force
                    $device | Add-Member -NotePropertyName e2e_positions_s -NotePropertyValue $profile.e2e_positions_s -Force
                    $device | Add-Member -NotePropertyName powm_s -NotePropertyValue $profile.powm_s -Force
                    $device | Add-Member -NotePropertyName efficiency_positions_per_joule -NotePropertyValue $profile.efficiency_positions_per_joule -Force
                }
                $normalized = $record | ConvertTo-Json -Depth 6 -Compress
                [IO.File]::AppendAllText($target, $normalized + [Environment]::NewLine, $utf8NoBom)
            }
            catch {
                Write-RelayLog "Rejected remote resource record: $($_.Exception.Message)"
            }
        }
    }
    catch {
        Write-RelayLog "SSH resource stream failed: $($_.Exception.Message)"
    }
    Start-Sleep -Milliseconds $ReconnectDelayMilliseconds
}
