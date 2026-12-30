[CmdletBinding()]
param(
    [string] $UiExecutable = 'C:\Gapcoin\Gapcoin-Frontier\build\horizon-ui-feedback2\bin\GapMiner-Horizon.exe',
    [string] $UiSource = 'C:\Gapcoin\Gapcoin-Frontier\src\qt\frontier\main.cpp',
    [string] $EngineExecutable = 'C:\Gapcoin\GapMiner-Unified\bin\gapminer.exe',
    [string] $CpuBenchmarkExecutable = 'C:\Gapcoin\GapMiner-Unified\bin\cpu-crt-bench.exe',
    [string] $GpuBenchmarkExecutable = 'C:\Gapcoin\GapMiner-Unified\build\cuda-ninja4\bin\gapminer-gpu-crt-bench.exe',
    [string] $RnsC3bBenchmarkExecutable = 'C:\Gapcoin\GapMiner-Unified\build\e03d-rns-c3b-packaged-v1\e03d-rns-c3b-bench.exe',
    [string] $RnsC0Fixture = 'C:\Gapcoin\GapMiner-Unified\build\e03d-fixed-base-rns-cuda-fixture-v1\e03d-rns-c0-fixture.bin',
    [string] $RnsC1Fixture = 'C:\Gapcoin\GapMiner-Unified\build\e03d-fixed-base-rns-cuda-c1-fixture-v1\e03d-rns-c1-fixture.bin',
    [string] $RnsC2Fixture = 'C:\Gapcoin\GapMiner-Unified\build\e03d-fixed-base-rns-cuda-c2-fixture-v1\e03d-rns-c2-fixture.bin',
    [string] $MinerRuntimeDirectory = 'C:\Gapcoin\GapMiner-Unified\release\GapMiner-Unified-GPU-CRT-certified-20260803\bin',
    [string] $CrtDirectory = 'C:\Gapcoin\GapMiner-Unified\crt',
    [string] $HorizonSourceRoot = 'C:\Gapcoin\Gapcoin-Frontier',
    [string] $EngineSourceRoot = 'C:\Gapcoin\GapMiner-Unified',
    [string] $GplV3Text = 'C:\Gapcoin\toolchain\msys64\ucrt64\share\licenses\xz\COPYING.GPLv3',
    [string] $QtBinDirectory = 'C:\Gapcoin\toolchain\msys64\ucrt64\bin',
    [string] $OutputRoot = 'C:\Gapcoin\qa-temp',
    [string] $BundleName = ('GapMiner-Horizon-0.16.3-v1.1.0-public-test-' +
        [DateTime]::UtcNow.ToString('yyyyMMddTHHmmssZ'))
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$ExpectedUiSha256 = 'B05E3BA6799A28E1F558CE32E0205D35107E3C21D058B7768F90E5F52ADF3278'
$ExpectedUiSourceSha256 = '9FA5EE6BA7125F2213A5987BFC56160AD2375763ED62E0D72AD5AD10A033F63F'
$ExpectedEngineSha256 = 'A804E1217B085B67E86BECE9EAF2059C980FE6F2C1594C80A13613F06FDA179D'
$ExpectedCpuBenchmarkSha256 = '8E62A9C631B79BAB8CA99C5FD844D2EA2B25FB18579F525869EB4EA97BAF9A00'
$ExpectedGpuBenchmarkSha256 = '58954479FA78ACE5E9BA4060B5A87249A209F02E11F122ED3E7D32BA17D6B601'
$ExpectedRnsC3bBenchmarkSha256 = '3E78A4F7067B617F9004823B1A640B06474B1E48EA6998F32BF40CC8833F7E5F'
$ExpectedRnsC0FixtureSha256 = 'DD20509F87AD5FB05378C2D7B5AD375809DBE7853430C5C19EEAB8EF72578140'
$ExpectedRnsC1FixtureSha256 = 'EC697D4A9DBAEB9D32F54340BADABF17F33A15F503C44FF16CF965B8F81B1063'
$ExpectedRnsC2FixtureSha256 = 'E0232CD9AE88BC08B385E3BBAB61B3D6D4F91056545003A48ACB2C72F11F7A12'
$ForbiddenEngineSha256 = '3A21E40539D9CFBEE2FA88455937D93004995FAD0E93231015F3C70CBB1F18B1'
$ExpectedCudaSha256 = 'F59ADB9916775CB200877D518F10D9D85B096A2E25EFA37BE3188A7993DACF3F'
$ExpectedCrtSha256 = '6D04340BAD9D805770A2E87511062B45283E8BA97C1EEFE04134D5C84288A565'
$ExpectedWinPthreadSha256 = '4BD23B274A3A96FF8114D0069E69177FD0C88911A987F530FABC12A2CC5B5ECC'

function Resolve-RequiredPath([string] $Path, [string] $PathType)
{
    $resolved = [IO.Path]::GetFullPath($Path)
    if (-not (Test-Path -LiteralPath $resolved -PathType $PathType)) {
        throw "Required $PathType does not exist: $resolved"
    }
    return $resolved
}

function Assert-Sha256([string] $Path, [string] $Expected, [string] $Role)
{
    $actual = (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash
    if ($actual -cne $Expected) {
        throw "$Role SHA-256 drift: expected $Expected, got $actual at $Path"
    }
}

function Write-NewUtf8([string] $Path, [string] $Text)
{
    $bytes = [Text.UTF8Encoding]::new($false).GetBytes($Text)
    $stream = [IO.File]::Open($Path, [IO.FileMode]::CreateNew,
                              [IO.FileAccess]::Write, [IO.FileShare]::Read)
    try {
        $stream.Write($bytes, 0, $bytes.Length)
        $stream.Flush($true)
    }
    finally {
        $stream.Dispose()
    }
}

function Copy-SourceFile([string] $Source, [string] $Base, [string] $Destination)
{
    $relative = [IO.Path]::GetRelativePath($Base, $Source)
    $target = Join-Path $Destination $relative
    [void][IO.Directory]::CreateDirectory((Split-Path $target -Parent))
    Copy-Item -LiteralPath $Source -Destination $target
}

function Assert-NoPrivateReleaseMaterial([string] $Root)
{
    $forbidden = @(
        'C:\Users\wizz',
        'C:\Users\toto',
        '192.168.1.85',
        'gapcoinrpcuser='
    )
    $bad = @()
    foreach ($file in @(Get-ChildItem -LiteralPath $Root -Recurse -File | Where-Object {
        ($_.Length -le 16MB -and
         $_.Extension -match '^\.(txt|md|json|jsonl|cpp|h|cu|ps1|cmake|in|qrc)$') -or
        $_.Name -in @('CMakeLists.txt', 'Makefile', '.gitmodules', '.gitignore')
    })) {
        $text = [IO.File]::ReadAllText($file.FullName)
        foreach ($needle in $forbidden) {
            if ($text.IndexOf($needle, [StringComparison]::OrdinalIgnoreCase) -ge 0) {
                $bad += "$($file.FullName):$needle"
            }
        }
    }
    if ($bad.Count -ne 0) {
        throw "Private material found in public package: $($bad -join '; ')"
    }
}

function Get-PeImports([string] $File, [string] $Objdump)
{
    $lines = @(& $Objdump -p $File 2>&1)
    if ($LASTEXITCODE -ne 0) {
        throw "objdump failed for $File"
    }
    $imports = @()
    foreach ($line in $lines) {
        if ([string]$line -match '^\s*DLL Name:\s*(\S+)\s*$') {
            $imports += $Matches[1]
        }
    }
    return @($imports | Sort-Object -Unique)
}

function Complete-PeClosureFromRuntimeDirectory(
    [string] $ApplicationDirectory,
    [string[]] $Seeds,
    [string] $RuntimeDirectory,
    [string] $Objdump)
{
    $system32 = Join-Path $env:SystemRoot 'System32'
    $pending = [Collections.Generic.Queue[string]]::new()
    foreach ($seed in $Seeds) {
        $pending.Enqueue([IO.Path]::GetFullPath($seed))
    }
    $visited = [Collections.Generic.HashSet[string]]::new(
        [StringComparer]::OrdinalIgnoreCase)
    $copied = [Collections.Generic.List[string]]::new()

    while ($pending.Count -gt 0) {
        $file = $pending.Dequeue()
        if (-not $visited.Add($file)) { continue }
        foreach ($import in @(Get-PeImports $file $Objdump)) {
            if ($import -match '^(?i)(api-ms-|ext-ms-)') { continue }
            $local = Join-Path $ApplicationDirectory $import
            if (Test-Path -LiteralPath $local -PathType Leaf) {
                $pending.Enqueue([IO.Path]::GetFullPath($local))
                continue
            }
            $system = Join-Path $system32 $import
            if (Test-Path -LiteralPath $system -PathType Leaf) { continue }
            $source = Join-Path $RuntimeDirectory $import
            if (-not (Test-Path -LiteralPath $source -PathType Leaf)) {
                throw "Required UI import is absent from Qt runtime: $import (importer $file)"
            }
            Copy-Item -LiteralPath $source -Destination $local
            [void]$copied.Add($import)
            $pending.Enqueue([IO.Path]::GetFullPath($local))
        }
    }
    return @($copied | Sort-Object -Unique)
}

function Test-PeClosure(
    [string] $PackageRoot,
    [string] $ApplicationDirectory,
    [string[]] $Seeds,
    [string] $Objdump)
{
    $system32 = Join-Path $env:SystemRoot 'System32'
    $pending = [Collections.Generic.Queue[string]]::new()
    foreach ($seed in $Seeds) {
        $pending.Enqueue([IO.Path]::GetFullPath($seed))
    }
    $visited = [Collections.Generic.HashSet[string]]::new(
        [StringComparer]::OrdinalIgnoreCase)
    $unresolved = [Collections.Generic.List[object]]::new()
    $edges = 0

    while ($pending.Count -gt 0) {
        $file = $pending.Dequeue()
        if (-not $visited.Add($file)) { continue }
        foreach ($import in @(Get-PeImports $file $Objdump)) {
            $edges++
            if ($import -match '^(?i)(api-ms-|ext-ms-)') { continue }
            $local = Join-Path $ApplicationDirectory $import
            if (Test-Path -LiteralPath $local -PathType Leaf) {
                $pending.Enqueue([IO.Path]::GetFullPath($local))
                continue
            }
            $system = Join-Path $system32 $import
            if (Test-Path -LiteralPath $system -PathType Leaf) { continue }
            [void]$unresolved.Add([ordered]@{
                importer = $file.Substring($PackageRoot.Length).TrimStart('\').Replace('\', '/')
                import = $import
            })
        }
    }

    return [ordered]@{
        seed_count = $Seeds.Count
        visited_files = $visited.Count
        import_edges = $edges
        unresolved = @($unresolved)
    }
}

function Assert-NoForbiddenEngine([string] $Root)
{
    foreach ($file in @(Get-ChildItem -LiteralPath $Root -Recurse -File)) {
        if ((Get-FileHash -LiteralPath $file.FullName -Algorithm SHA256).Hash -ceq
            $ForbiddenEngineSha256) {
            throw "Forbidden pre-fix engine found in package: $($file.FullName)"
        }
    }
}

function Assert-Manifest([string] $Root)
{
    $manifestPath = Join-Path $Root 'RELEASE-MANIFEST.json'
    $manifest = Get-Content -LiteralPath $manifestPath -Raw |
        ConvertFrom-Json -ErrorAction Stop
    $bad = @()
    foreach ($entry in @($manifest.files)) {
        $path = Join-Path $Root ([string]$entry.path).Replace('/', '\')
        if (-not (Test-Path -LiteralPath $path -PathType Leaf) -or
            [uint64](Get-Item -LiteralPath $path).Length -ne [uint64]$entry.bytes -or
            (Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash -cne
                [string]$entry.sha256) {
            $bad += [string]$entry.path
        }
    }
    if ($bad.Count -ne 0) {
        throw "Manifest verification failed: $($bad -join ', ')"
    }
    return $manifest
}

function Invoke-CleanUiLoaderSmoke([string] $Executable, [string] $WorkingDirectory)
{
    $start = [Diagnostics.ProcessStartInfo]::new()
    $start.FileName = $Executable
    $start.Arguments = '--version'
    $start.WorkingDirectory = $WorkingDirectory
    $start.UseShellExecute = $false
    $start.CreateNoWindow = $true
    $start.RedirectStandardOutput = $true
    $start.RedirectStandardError = $true
    $start.Environment.Clear()
    $start.Environment['SystemRoot'] = $env:SystemRoot
    $start.Environment['WINDIR'] = $env:SystemRoot
    $start.Environment['PATH'] =
        (Join-Path $env:SystemRoot 'System32') + ';' + $env:SystemRoot
    $start.Environment['TEMP'] = $env:TEMP
    $start.Environment['TMP'] = $env:TEMP
    $start.Environment['QT_QPA_PLATFORM'] = 'windows'
    $start.Environment['GAPMINER_R4_AUTOSTART'] = '0'

    $process = [Diagnostics.Process]::new()
    $process.StartInfo = $start
    if (-not $process.Start()) { throw 'Clean UI loader process did not start' }
    if (-not $process.WaitForExit(15000)) {
        $process.Kill($true)
        $process.WaitForExit()
        throw 'Clean UI loader smoke timed out'
    }
    $stdout = $process.StandardOutput.ReadToEnd().Trim()
    $stderr = $process.StandardError.ReadToEnd().Trim()
    $exitCode = $process.ExitCode
    $process.Dispose()
    if ($exitCode -ne 0) {
        throw "Clean UI loader smoke failed with exit $exitCode; stderr=$stderr"
    }
    return [ordered]@{
        command = 'GapMiner-Horizon.exe --version'
        path = 'System32;Windows only'
        qt_platform = 'windows (bundled qwindows.dll)'
        exit_code = $exitCode
        stdout = $stdout
        stderr = $stderr
    }
}

function Invoke-FreshProfileUiSmoke(
    [string] $Executable,
    [string] $WorkingDirectory,
    [string] $ProfileRoot,
    [string] $ScreenshotPath,
    [string] $StatePath)
{
    $roaming = Join-Path $ProfileRoot 'AppData\Roaming'
    $local = Join-Path $ProfileRoot 'AppData\Local'
    $temp = Join-Path $ProfileRoot 'Temp'
    foreach ($directory in @($ProfileRoot, $roaming, $local, $temp)) {
        [void][IO.Directory]::CreateDirectory($directory)
    }
    $start = [Diagnostics.ProcessStartInfo]::new()
    $start.FileName = $Executable
    $start.Arguments = ('--screenshot "{0}" --qa-state-json "{1}" ' +
        '--qa-capture-delay-ms 1400 --exit-after-screenshot') -f
        $ScreenshotPath, $StatePath
    $start.WorkingDirectory = $WorkingDirectory
    $start.UseShellExecute = $false
    $start.CreateNoWindow = $true
    $start.RedirectStandardOutput = $true
    $start.RedirectStandardError = $true
    $start.Environment.Clear()
    $start.Environment['SystemRoot'] = $env:SystemRoot
    $start.Environment['WINDIR'] = $env:SystemRoot
    $start.Environment['PATH'] =
        (Join-Path $env:SystemRoot 'System32') + ';' + $env:SystemRoot
    $start.Environment['APPDATA'] = $roaming
    $start.Environment['LOCALAPPDATA'] = $local
    $start.Environment['USERPROFILE'] = $ProfileRoot
    $start.Environment['HOME'] = $ProfileRoot
    $start.Environment['TEMP'] = $temp
    $start.Environment['TMP'] = $temp
    $start.Environment['QT_QPA_PLATFORM'] = 'windows'
    $start.Environment['GAPMINER_R4_AUTOSTART'] = '0'

    $process = [Diagnostics.Process]::new()
    $process.StartInfo = $start
    if (-not $process.Start()) { throw 'Fresh-profile UI process did not start' }
    if (-not $process.WaitForExit(20000)) {
        $process.Kill($true)
        $process.WaitForExit()
        throw 'Fresh-profile UI smoke timed out'
    }
    $stdout = $process.StandardOutput.ReadToEnd().Trim()
    $stderr = $process.StandardError.ReadToEnd().Trim()
    $exitCode = $process.ExitCode
    $process.Dispose()
    if ($exitCode -ne 0) {
        throw "Fresh-profile UI smoke failed with exit $exitCode; stderr=$stderr"
    }
    if (-not (Test-Path -LiteralPath $ScreenshotPath -PathType Leaf) -or
        (Get-Item -LiteralPath $ScreenshotPath).Length -lt 10000) {
        throw 'Fresh-profile screenshot is missing or implausibly small'
    }
    $state = Get-Content -LiteralPath $StatePath -Raw | ConvertFrom-Json -ErrorAction Stop
    $expectedDataPrefix = [IO.Path]::GetFullPath($local)
    $actualDataPath = [IO.Path]::GetFullPath([string]$state.application_data_path)
    $violations = @()
    if ([string]$state.schema -cne 'gapminer-horizon-fresh-profile-state-v1') {
        $violations += 'schema'
    }
    if ([string]$state.application_name -cne 'GapMiner Horizon Community') {
        $violations += 'application_name'
    }
    if (-not $actualDataPath.StartsWith($expectedDataPrefix,
            [StringComparison]::OrdinalIgnoreCase)) {
        $violations += 'application_data_path'
    }
    if ([int]$state.user_settings_key_count -ne 0) {
        $violations += 'user_settings_key_count'
    }
    if ([int]$state.wallet_profile_count -ne 1 -or
        [int]$state.wallet_profile_index -ne 0 -or
        -not [string]::IsNullOrEmpty([string]$state.wallet_profile_path)) {
        $violations += 'wallet_profile_selection'
    }
    if ([string]$state.rpc_url -cne 'http://127.0.0.1' -or
        [bool]$state.rpc_user_present -or [bool]$state.rpc_password_present) {
        $violations += 'rpc_identity'
    }
    if (-not [string]::IsNullOrEmpty([string]$state.wallet_data_directory)) {
        $violations += 'wallet_data_directory'
    }
    if ([int]$state.persistent_history_records -ne 0) {
        $violations += 'persistent_history_records'
    }
    if ($violations.Count -ne 0) {
        throw "Fresh-profile isolation failed: $($violations -join ', ')"
    }
    return [ordered]@{
        status = 'PASS'
        exit_code = $exitCode
        profile_root = $ProfileRoot
        screenshot = $ScreenshotPath
        screenshot_sha256 = (Get-FileHash -LiteralPath $ScreenshotPath -Algorithm SHA256).Hash
        state = $StatePath
        state_sha256 = (Get-FileHash -LiteralPath $StatePath -Algorithm SHA256).Hash
        assertions = @(
            'public application storage namespace',
            'zero inherited user/profile settings (read-only PGL cache metadata allowed)',
            'manual wallet selected',
            'loopback RPC default without credentials',
            'empty wallet data directory',
            'zero inherited exact-gap history')
        stdout = $stdout
        stderr = $stderr
    }
}

function Invoke-HorizonSourceBuildSmoke([string] $SourceRoot,
                                        [string] $BuildRoot,
                                        [string] $ToolDirectory)
{
    $cmake = Resolve-RequiredPath (Join-Path $ToolDirectory 'cmake.exe') 'Leaf'
    $ninja = Resolve-RequiredPath (Join-Path $ToolDirectory 'ninja.exe') 'Leaf'
    [void][IO.Directory]::CreateDirectory($BuildRoot)
    $previousPath = $env:Path
    try {
        $env:Path = $ToolDirectory + ';' + $env:Path
        $configureOutput = @(& $cmake -S $SourceRoot -B $BuildRoot -G Ninja `
            -DCMAKE_BUILD_TYPE=Release 2>&1)
        if ($LASTEXITCODE -ne 0) { throw 'Extracted Horizon source configure failed' }
        $buildOutput = @(& $cmake --build $BuildRoot -j 2 2>&1)
        if ($LASTEXITCODE -ne 0) { throw 'Extracted Horizon source build failed' }
        $testOutput = @(& $cmake --build $BuildRoot --target test 2>&1)
        if ($LASTEXITCODE -ne 0) { throw 'Extracted Horizon source regression suite failed' }
    }
    finally {
        $env:Path = $previousPath
    }
    return [ordered]@{
        configure = 'PASS'
        build = 'PASS'
        ctest = 'PASS'
        source = $SourceRoot
        build_root = $BuildRoot
        generator = (Split-Path $ninja -Leaf)
        configure_log_tail = @($configureOutput | Select-Object -Last 8)
        build_log_tail = @($buildOutput | Select-Object -Last 8)
        test_log_tail = @($testOutput | Select-Object -Last 24)
    }
}

$ui = Resolve-RequiredPath $UiExecutable 'Leaf'
$uiSource = Resolve-RequiredPath $UiSource 'Leaf'
$engine = Resolve-RequiredPath $EngineExecutable 'Leaf'
$cpuBenchmark = Resolve-RequiredPath $CpuBenchmarkExecutable 'Leaf'
$gpuBenchmark = Resolve-RequiredPath $GpuBenchmarkExecutable 'Leaf'
$rnsC3bBenchmark = Resolve-RequiredPath $RnsC3bBenchmarkExecutable 'Leaf'
$rnsC0 = Resolve-RequiredPath $RnsC0Fixture 'Leaf'
$rnsC1 = Resolve-RequiredPath $RnsC1Fixture 'Leaf'
$rnsC2 = Resolve-RequiredPath $RnsC2Fixture 'Leaf'
$minerRuntime = Resolve-RequiredPath $MinerRuntimeDirectory 'Container'
$crtSource = Resolve-RequiredPath $CrtDirectory 'Container'
$horizonSource = Resolve-RequiredPath $HorizonSourceRoot 'Container'
$engineSource = Resolve-RequiredPath $EngineSourceRoot 'Container'
$gplText = Resolve-RequiredPath $GplV3Text 'Leaf'
$qtBin = Resolve-RequiredPath $QtBinDirectory 'Container'
$output = [IO.Path]::GetFullPath($OutputRoot)
$windeployqt = Resolve-RequiredPath (Join-Path $qtBin 'windeployqt6.exe') 'Leaf'
$objdump = Resolve-RequiredPath (Join-Path $qtBin 'objdump.exe') 'Leaf'
$cudaSource = Resolve-RequiredPath (Join-Path $minerRuntime 'gapminer-cuda.dll') 'Leaf'

Assert-Sha256 $ui $ExpectedUiSha256 'Horizon UI'
Assert-Sha256 $uiSource $ExpectedUiSourceSha256 'Horizon UI source'
Assert-Sha256 $engine $ExpectedEngineSha256 'Stable engine'
Assert-Sha256 $cpuBenchmark $ExpectedCpuBenchmarkSha256 'CPU CRT benchmark'
Assert-Sha256 $gpuBenchmark $ExpectedGpuBenchmarkSha256 'GPU CRT benchmark'
Assert-Sha256 $rnsC3bBenchmark $ExpectedRnsC3bBenchmarkSha256 'RNS C3b benchmark'
Assert-Sha256 $rnsC0 $ExpectedRnsC0FixtureSha256 'RNS C0 fixture'
Assert-Sha256 $rnsC1 $ExpectedRnsC1FixtureSha256 'RNS C1 fixture'
Assert-Sha256 $rnsC2 $ExpectedRnsC2FixtureSha256 'RNS C2 fixture'
Assert-Sha256 $cudaSource $ExpectedCudaSha256 'CUDA plugin'
Assert-Sha256 (Join-Path $crtSource 'crt-22m-512s-761-verified.txt') `
    $ExpectedCrtSha256 'Verified M22 CRT geometry'

[void][IO.Directory]::CreateDirectory($output)
$stage = Join-Path $output ($BundleName + '.staging-' + [guid]::NewGuid().ToString('N'))
$final = Join-Path $output $BundleName
$zip = $final + '.zip'
$extractRoot = $final + '.extracted-qa'
$sourceBuildRoot = $final + '.source-build-qa'
$validationPath = $final + '.validation.json'
$freshProfileRoot = $final + '.fresh-profile-qa'
$freshScreenshotPath = $final + '.fresh-profile.png'
$freshStatePath = $final + '.fresh-profile-state.json'
foreach ($target in @($stage, $final, $zip, $extractRoot, $sourceBuildRoot,
                      $validationPath, $freshProfileRoot, $freshScreenshotPath,
                      $freshStatePath)) {
    if (Test-Path -LiteralPath $target) {
        throw "Create-only target already exists: $target"
    }
}

[void][IO.Directory]::CreateDirectory($stage)
$uiDestination = Join-Path $stage 'GapMiner-Horizon.exe'
Copy-Item -LiteralPath $ui -Destination $uiDestination

& $windeployqt --release --force --compiler-runtime --no-translations `
    --no-opengl-sw --no-ffmpeg --exclude-plugins qopensslbackend `
    --dir $stage $uiDestination
if ($LASTEXITCODE -ne 0) { throw "windeployqt failed with exit $LASTEXITCODE" }

$uiRuntimeSeeds = @($uiDestination) +
    @(Get-ChildItem -LiteralPath $stage -Recurse -File -Filter '*.dll' |
      ForEach-Object FullName)
$uiRuntimeCopies = @(Complete-PeClosureFromRuntimeDirectory `
    $stage $uiRuntimeSeeds $qtBin $objdump)
$rootWinPthread = Resolve-RequiredPath (Join-Path $stage 'libwinpthread-1.dll') 'Leaf'
Assert-Sha256 $rootWinPthread $ExpectedWinPthreadSha256 'UI libwinpthread runtime'

$minerStage = Join-Path $stage 'miner'
$crtStage = Join-Path $stage 'crt'
[void][IO.Directory]::CreateDirectory($minerStage)
[void][IO.Directory]::CreateDirectory($crtStage)
foreach ($dll in @(Get-ChildItem -LiteralPath $minerRuntime -File -Filter '*.dll' |
                   Sort-Object Name)) {
    Copy-Item -LiteralPath $dll.FullName -Destination (Join-Path $minerStage $dll.Name)
}
Copy-Item -LiteralPath $engine -Destination (Join-Path $minerStage 'gapminer.exe')
Copy-Item -LiteralPath $cpuBenchmark -Destination (Join-Path $minerStage 'cpu-crt-bench.exe')
Copy-Item -LiteralPath $gpuBenchmark -Destination (Join-Path $minerStage 'gpu-crt-bench.exe')
Copy-Item -LiteralPath $rnsC3bBenchmark -Destination (Join-Path $minerStage 'e03d-rns-c3b-bench.exe')
$rnsFixtureStage = Join-Path $minerStage 'rns-fixtures'
[void][IO.Directory]::CreateDirectory($rnsFixtureStage)
Copy-Item -LiteralPath $rnsC0 -Destination (Join-Path $rnsFixtureStage 'c0-fixture.bin')
Copy-Item -LiteralPath $rnsC1 -Destination (Join-Path $rnsFixtureStage 'c1-fixture.bin')
Copy-Item -LiteralPath $rnsC2 -Destination (Join-Path $rnsFixtureStage 'c2-fixture.bin')
foreach ($crtFile in @(Get-ChildItem -LiteralPath $crtSource -File -Filter 'crt-*.txt' |
                       Sort-Object Name)) {
    Copy-Item -LiteralPath $crtFile.FullName -Destination (Join-Path $crtStage $crtFile.Name)
}
$crtCatalogue = @()
foreach ($crtFile in @(Get-ChildItem -LiteralPath $crtStage -File -Filter 'crt-*.txt' |
                       Sort-Object Name)) {
    $crtCatalogue += [ordered]@{
        file = $crtFile.Name
        bytes = [uint64]$crtFile.Length
        sha256 = (Get-FileHash -LiteralPath $crtFile.FullName -Algorithm SHA256).Hash
        status = if ($crtFile.Name -eq 'crt-22m-512s-761-verified.txt') {
            'VERIFIED_DEFAULT'
        } elseif ($crtFile.Name -match 'experimental') {
            'EXPERIMENTAL_USER_OPT_IN'
        } else {
            'OPTIONAL_USER_OPT_IN'
        }
    }
}
Write-NewUtf8 (Join-Path $crtStage 'CRT-CATALOGUE.json') `
    (([ordered]@{ schema = 'gapminer-horizon-crt-catalogue-v1'; entries = $crtCatalogue } |
      ConvertTo-Json -Depth 5) + "`n")

Assert-Sha256 (Join-Path $minerStage 'gapminer.exe') $ExpectedEngineSha256 'Packaged engine'
Assert-Sha256 (Join-Path $minerStage 'cpu-crt-bench.exe') $ExpectedCpuBenchmarkSha256 'Packaged CPU CRT benchmark'
Assert-Sha256 (Join-Path $minerStage 'gpu-crt-bench.exe') $ExpectedGpuBenchmarkSha256 'Packaged GPU CRT benchmark'
Assert-Sha256 (Join-Path $minerStage 'e03d-rns-c3b-bench.exe') $ExpectedRnsC3bBenchmarkSha256 'Packaged RNS C3b benchmark'
Assert-Sha256 (Join-Path $rnsFixtureStage 'c0-fixture.bin') $ExpectedRnsC0FixtureSha256 'Packaged RNS C0 fixture'
Assert-Sha256 (Join-Path $rnsFixtureStage 'c1-fixture.bin') $ExpectedRnsC1FixtureSha256 'Packaged RNS C1 fixture'
Assert-Sha256 (Join-Path $rnsFixtureStage 'c2-fixture.bin') $ExpectedRnsC2FixtureSha256 'Packaged RNS C2 fixture'
Assert-Sha256 (Join-Path $minerStage 'gapminer-cuda.dll') $ExpectedCudaSha256 'Packaged CUDA plugin'
Assert-Sha256 (Join-Path $crtStage 'crt-22m-512s-761-verified.txt') $ExpectedCrtSha256 'Packaged CRT geometry'
Assert-Sha256 (Join-Path $minerStage 'libwinpthread-1.dll') $ExpectedWinPthreadSha256 'Miner libwinpthread runtime'

$docsStage = Join-Path $stage 'docs'
$licensesStage = Join-Path $stage 'licenses'
$sourceStage = Join-Path $stage 'source'
$horizonSourceStage = Join-Path $sourceStage 'GapMiner-Horizon'
$engineSourceStage = Join-Path $sourceStage 'GapMiner-Unified'
[void][IO.Directory]::CreateDirectory($docsStage)
[void][IO.Directory]::CreateDirectory($licensesStage)
[void][IO.Directory]::CreateDirectory($horizonSourceStage)
[void][IO.Directory]::CreateDirectory($engineSourceStage)

Copy-Item -LiteralPath (Join-Path $horizonSource 'doc\horizon-release\README.md') `
    -Destination (Join-Path $stage 'README.md')
Copy-Item -LiteralPath (Join-Path $horizonSource 'doc\horizon-release\CHANGELOG.md') `
    -Destination (Join-Path $stage 'CHANGELOG.md')
Copy-Item -LiteralPath (Join-Path $horizonSource 'doc\horizon-release\BUILD-WINDOWS-LINUX.md') `
    -Destination (Join-Path $docsStage 'BUILD-WINDOWS-LINUX.md')
Copy-Item -LiteralPath (Join-Path $horizonSource 'doc\horizon-release\THIRD-PARTY-NOTICES.md') `
    -Destination (Join-Path $stage 'THIRD-PARTY-NOTICES.md')
Copy-Item -LiteralPath (Join-Path $horizonSource 'COPYING') `
    -Destination (Join-Path $licensesStage 'HORIZON-MIT.txt')
Copy-Item -LiteralPath $gplText -Destination (Join-Path $licensesStage 'GPL-3.0.txt')
Copy-Item -LiteralPath (Join-Path $engineSource 'LICENSE') `
    -Destination (Join-Path $licensesStage 'GAPMINER-NOTICE.txt')

$frontierSourceDirectory = Join-Path $horizonSource 'src\qt\frontier'
foreach ($file in @(Get-ChildItem -LiteralPath $frontierSourceDirectory -File | Where-Object {
    $_.Name -eq 'CMakeLists.txt' -or $_.Extension -in @('.cpp', '.h', '.qrc', '.in', '.svg')
})) {
    Copy-SourceFile $file.FullName $horizonSource $horizonSourceStage
}
foreach ($file in @(Get-ChildItem -LiteralPath (Join-Path $horizonSource 'share\pixmaps\frontier') `
                           -Recurse -File)) {
    Copy-SourceFile $file.FullName $horizonSource $horizonSourceStage
}
Copy-SourceFile (Join-Path $horizonSource 'COPYING') $horizonSource $horizonSourceStage
Copy-SourceFile (Join-Path $horizonSource 'doc\horizon-release\README.md') `
    $horizonSource $horizonSourceStage
Copy-SourceFile (Join-Path $horizonSource 'doc\horizon-release\CHANGELOG.md') `
    $horizonSource $horizonSourceStage
Copy-SourceFile (Join-Path $horizonSource 'doc\horizon-release\BUILD-WINDOWS-LINUX.md') `
    $horizonSource $horizonSourceStage

foreach ($name in @('CMakeLists.txt', 'Makefile', 'LICENSE', '.gitmodules', '.gitignore')) {
    $sourceFile = Join-Path $engineSource $name
    if (Test-Path -LiteralPath $sourceFile -PathType Leaf) {
        Copy-SourceFile $sourceFile $engineSource $engineSourceStage
    }
}
foreach ($directoryName in @('src', 'third_party')) {
    $sourceDirectory = Join-Path $engineSource $directoryName
    foreach ($file in @(Get-ChildItem -LiteralPath $sourceDirectory -Recurse -File | Where-Object {
        $_.Extension -in @('.cpp', '.cc', '.c', '.h', '.hpp', '.cu', '.cuh', '.md', '.mk', '.in', '.cmake') -or
        $_.Name -match '^(LICENSE|COPYING|README|Makefile|CMakeLists\.txt)$'
    })) {
        Copy-SourceFile $file.FullName $engineSource $engineSourceStage
    }
}
foreach ($file in @(Get-ChildItem -LiteralPath (Join-Path $engineSource 'tools') -File | Where-Object {
    $_.Extension -in @('.cpp', '.h', '.cu', '.ps1') -and
    $_.Name -notmatch '^(run-|stage-|population-|row-|benchmark-.*\.ps1)'
})) {
    Copy-SourceFile $file.FullName $engineSource $engineSourceStage
}

$uiSeeds = @($uiDestination) +
    @(Get-ChildItem -LiteralPath $stage -Recurse -File -Filter '*.dll' |
      Where-Object { -not $_.FullName.StartsWith($minerStage, [StringComparison]::OrdinalIgnoreCase) } |
      ForEach-Object FullName)
$minerSeeds = @((Join-Path $minerStage 'gapminer.exe'),
                (Join-Path $minerStage 'cpu-crt-bench.exe'),
                (Join-Path $minerStage 'gpu-crt-bench.exe'),
                (Join-Path $minerStage 'e03d-rns-c3b-bench.exe'),
                (Join-Path $minerStage 'gapminer-cuda.dll'))
$uiClosure = Test-PeClosure $stage $stage $uiSeeds $objdump
$minerClosure = Test-PeClosure $stage $minerStage $minerSeeds $objdump
if (@($uiClosure.unresolved).Count -ne 0) {
    throw "Unresolved UI imports: $($uiClosure.unresolved | ConvertTo-Json -Compress)"
}
if (@($minerClosure.unresolved).Count -ne 0) {
    throw "Unresolved miner imports: $($minerClosure.unresolved | ConvertTo-Json -Compress)"
}
Assert-NoForbiddenEngine $stage
Assert-NoPrivateReleaseMaterial $stage

$entries = @()
foreach ($file in @(Get-ChildItem -LiteralPath $stage -Recurse -File | Sort-Object FullName)) {
    $relative = $file.FullName.Substring($stage.Length).TrimStart('\').Replace('\', '/')
    $entries += [ordered]@{
        path = $relative
        bytes = [uint64]$file.Length
        sha256 = (Get-FileHash -LiteralPath $file.FullName -Algorithm SHA256).Hash
    }
}
$manifest = [ordered]@{
    schema = 'gapminer-horizon-public-release-v2'
    status = 'CREATE_ONLY_CANDIDATE'
    created_utc = [DateTime]::UtcNow.ToString('o')
    executable = 'GapMiner-Horizon.exe'
    pins = [ordered]@{
        ui_sha256 = $ExpectedUiSha256
        ui_source_sha256 = $ExpectedUiSourceSha256
        engine_sha256 = $ExpectedEngineSha256
        cpu_crt_benchmark_sha256 = $ExpectedCpuBenchmarkSha256
        gpu_crt_benchmark_sha256 = $ExpectedGpuBenchmarkSha256
        rns_c3b_benchmark_sha256 = $ExpectedRnsC3bBenchmarkSha256
        rns_c0_fixture_sha256 = $ExpectedRnsC0FixtureSha256
        rns_c1_fixture_sha256 = $ExpectedRnsC1FixtureSha256
        rns_c2_fixture_sha256 = $ExpectedRnsC2FixtureSha256
        forbidden_engine_sha256 = $ForbiddenEngineSha256
        cuda_sha256 = $ExpectedCudaSha256
        crt_sha256 = $ExpectedCrtSha256
        libwinpthread_sha256 = $ExpectedWinPthreadSha256
    }
    source_contract = [ordered]@{
        horizon_source = 'source/GapMiner-Horizon'
        engine_source = 'source/GapMiner-Unified'
        windows_linux_build_guide = 'docs/BUILD-WINDOWS-LINUX.md'
        crt_catalogue = 'crt/CRT-CATALOGUE.json'
        crt_file_count = $crtCatalogue.Count
        optimization_profiles = @('portable-generic', 'machine-native')
    }
    loader_contract = [ordered]@{
        ui_runtime_location = 'beside GapMiner-Horizon.exe'
        miner_runtime_location = 'miner/'
        system_search = 'System32 only beyond application directory'
        ui_runtime_copied_from_qt_bin = $uiRuntimeCopies
        ui_static_closure = $uiClosure
        miner_static_closure = $minerClosure
    }
    files = $entries
}
Write-NewUtf8 (Join-Path $stage 'RELEASE-MANIFEST.json') `
    (($manifest | ConvertTo-Json -Depth 10) + "`n")

$sumLines = @()
foreach ($file in @(Get-ChildItem -LiteralPath $stage -Recurse -File | Sort-Object FullName)) {
    $relative = $file.FullName.Substring($stage.Length).TrimStart('\').Replace('\', '/')
    $sumLines += '{0} *{1}' -f
        (Get-FileHash -LiteralPath $file.FullName -Algorithm SHA256).Hash, $relative
}
Write-NewUtf8 (Join-Path $stage 'SHA256SUMS.txt') (($sumLines -join "`n") + "`n")

Move-Item -LiteralPath $stage -Destination $final
[void](Assert-Manifest $final)
Assert-NoForbiddenEngine $final
Assert-NoPrivateReleaseMaterial $final

Compress-Archive -LiteralPath $final -DestinationPath $zip -CompressionLevel Optimal
[void][IO.Directory]::CreateDirectory($extractRoot)
Expand-Archive -LiteralPath $zip -DestinationPath $extractRoot
$extracted = Join-Path $extractRoot (Split-Path $final -Leaf)
[void](Assert-Manifest $extracted)
Assert-NoForbiddenEngine $extracted
Assert-NoPrivateReleaseMaterial $extracted

$extractedUi = Join-Path $extracted 'GapMiner-Horizon.exe'
$extractedMiner = Join-Path $extracted 'miner'
$extractedUiSeeds = @($extractedUi) +
    @(Get-ChildItem -LiteralPath $extracted -Recurse -File -Filter '*.dll' |
      Where-Object { -not $_.FullName.StartsWith($extractedMiner, [StringComparison]::OrdinalIgnoreCase) } |
      ForEach-Object FullName)
$extractedMinerSeeds = @((Join-Path $extractedMiner 'gapminer.exe'),
                          (Join-Path $extractedMiner 'cpu-crt-bench.exe'),
                          (Join-Path $extractedMiner 'gpu-crt-bench.exe'),
                          (Join-Path $extractedMiner 'e03d-rns-c3b-bench.exe'),
                          (Join-Path $extractedMiner 'gapminer-cuda.dll'))
$extractedUiClosure = Test-PeClosure $extracted $extracted $extractedUiSeeds $objdump
$extractedMinerClosure = Test-PeClosure $extracted $extractedMiner $extractedMinerSeeds $objdump
if (@($extractedUiClosure.unresolved).Count -ne 0 -or
    @($extractedMinerClosure.unresolved).Count -ne 0) {
    throw 'Extracted package import closure failed'
}

$loaderSmoke = Invoke-CleanUiLoaderSmoke $extractedUi $extracted
$freshProfileSmoke = Invoke-FreshProfileUiSmoke `
    $extractedUi $extracted $freshProfileRoot $freshScreenshotPath $freshStatePath
$sourceBuildSmoke = Invoke-HorizonSourceBuildSmoke `
    (Join-Path $extracted 'source\GapMiner-Horizon\src\qt\frontier') `
    $sourceBuildRoot $qtBin
$manifestPath = Join-Path $final 'RELEASE-MANIFEST.json'
$validation = [ordered]@{
    schema = 'gapminer-horizon-package-validation-v1'
    status = 'PASS'
    validated_utc = [DateTime]::UtcNow.ToString('o')
    package_directory = $final
    zip = $zip
    zip_sha256 = (Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash
    extracted_copy = $extracted
    manifest_sha256 = (Get-FileHash -LiteralPath $manifestPath -Algorithm SHA256).Hash
    ui_static_closure = $extractedUiClosure
    miner_static_closure = $extractedMinerClosure
    clean_ui_loader = $loaderSmoke
    fresh_profile_isolation = $freshProfileSmoke
    extracted_source_build = $sourceBuildSmoke
    forbidden_engine_present = $false
}
Write-NewUtf8 $validationPath (($validation | ConvertTo-Json -Depth 10) + "`n")
$validation | ConvertTo-Json -Depth 10
