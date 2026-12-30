param(
    [Parameter(Mandatory = $true)]
    [ValidateSet('preprocess', 'compile', 'link')]
    [string]$Phase
)

$ErrorActionPreference = 'Stop'
$repo = 'C:\Gapcoin\Gapcoin-Frontier'
$sourceDir = Join-Path $repo 'src\qt\frontier'
$build = Join-Path $repo 'build\horizon-ui-feedback2'
$toolchain = 'C:\Gapcoin\toolchain\msys64\ucrt64'
$compiler = Join-Path $toolchain 'bin\c++.exe'
$keep = Join-Path $build 'keep-horizon-main'
$source = Join-Path $sourceDir 'main.cpp'
$preprocessed = Join-Path $keep 'main.ii'
$object = Join-Path $build 'CMakeFiles\frontier-client-p0.dir\main.cpp.obj'

New-Item -ItemType Directory -Force -Path $keep | Out-Null
$env:PATH = (Join-Path $toolchain 'bin') + ';' + $env:PATH
$common = @(
    '-DMINGW_HAS_SECURE_API=1', '-DQT_CORE_LIB', '-DQT_GUI_LIB',
    '-DQT_NEEDS_QMAIN', '-DQT_NETWORK_LIB', '-DQT_NO_DEBUG',
    '-DQT_WIDGETS_LIB', '-DUNICODE', '-DWIN32', '-DWIN64',
    '-D_ENABLE_EXTENDED_ALIGNED_STORAGE', '-D_UNICODE', '-D_WIN64',
    '-isystem', (Join-Path $toolchain 'include\qt6\QtCore'),
    '-isystem', (Join-Path $toolchain 'include\qt6'),
    '-isystem', (Join-Path $toolchain 'share\qt6\mkspecs\win32-g++'),
    '-isystem', (Join-Path $toolchain 'include\qt6\QtGui'),
    '-isystem', (Join-Path $toolchain 'include\qt6\QtNetwork'),
    '-isystem', (Join-Path $toolchain 'include\qt6\QtWidgets'),
    '-O1', '-DNDEBUG'
)

if ($Phase -eq 'preprocess') {
    & $compiler @common -E $source -o $preprocessed
} elseif ($Phase -eq 'compile') {
    & $compiler -O1 -DNDEBUG -c $preprocessed -o $object
} else {
    Set-Location -LiteralPath $build
    $objects = @(
        'CMakeFiles/frontier-client-p0.dir/archive_export_workspace.cpp.obj',
        'CMakeFiles/frontier-client-p0.dir/benchmark_workspace.cpp.obj',
        'CMakeFiles/frontier-client-p0.dir/legacy_benchmark_runner.cpp.obj',
        'CMakeFiles/frontier-client-p0.dir/blockchain_science_workspace.cpp.obj',
        'CMakeFiles/frontier-client-p0.dir/device_control_sidecar.cpp.obj',
        'CMakeFiles/frontier-client-p0.dir/direct_block_index.cpp.obj',
        'CMakeFiles/frontier-client-p0.dir/gap_science_workspace.cpp.obj',
        'CMakeFiles/frontier-client-p0.dir/main.cpp.obj',
        'CMakeFiles/frontier-client-p0.dir/pool_workspace.cpp.obj',
        'CMakeFiles/frontier-client-p0.dir/prime_gap_list_catalog.cpp.obj',
        'CMakeFiles/frontier-client-p0.dir/telemetry.cpp.obj',
        'CMakeFiles/frontier-client-p0.dir/target_curve.cpp.obj',
        'CMakeFiles/frontier-client-p0.dir/frontier-client.rc.obj',
        'CMakeFiles/frontier-client-p0.dir/frontier-client-p0_autogen/EWIEGA46WW/qrc_frontier_assets.cpp.obj'
    )
    $libraries = @(
        (Join-Path $toolchain 'lib/libQt6Network.dll.a'),
        (Join-Path $toolchain 'lib/libQt6Widgets.dll.a'), '-lws2_32',
        (Join-Path $toolchain 'lib/libQt6Gui.dll.a'),
        (Join-Path $toolchain 'lib/libQt6Core.dll.a'),
        '-lmpr', '-luserenv', '-lmingw32',
        (Join-Path $toolchain 'lib/libQt6EntryPoint.a'),
        '-lshell32', '-ld3d11', '-ldxgi', '-ldxguid', '-ld3d12',
        '-lkernel32', '-luser32', '-lgdi32', '-lwinspool', '-lshell32',
        '-lole32', '-loleaut32', '-luuid', '-lcomdlg32', '-ladvapi32'
    )
    & $compiler -O3 -DNDEBUG -mwindows -static-libgcc -static-libstdc++ `
        @objects -o 'bin/GapMiner-Horizon.exe' `
        '-Wl,--out-implib,libGapMiner-Horizon.dll.a' `
        '-Wl,--major-image-version,0,--minor-image-version,0' @libraries
}
if ($LASTEXITCODE -ne 0) {
    throw "$Phase failed with exit code $LASTEXITCODE"
}
Write-Output "PHASE_PASS $Phase"
