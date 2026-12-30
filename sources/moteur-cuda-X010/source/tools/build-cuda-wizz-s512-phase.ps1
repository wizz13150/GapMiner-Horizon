param(
    [Parameter(Mandatory = $true)]
    [ValidateSet('host-preprocess', 'device-preprocess', 'cudafe', 'cicc',
                 'ptxas', 'fatbinary', 'host-object', 'link')]
    [string]$Phase,
    [switch]$E03c5SpeculativeCeiling
)

$ErrorActionPreference = 'Stop'

$repo = 'C:\Gapcoin\GapMiner-Unified'
$build = Join-Path $repo 'build\cuda-d15-ninja'
$keep = Join-Path $build 'keep-wizz-s512'
$cuda = 'C:\Gapcoin\toolchain\cuda-13.3-local\toolkit'
$vs = 'C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\Common7\Tools\VsDevCmd.bat'
$source = Join-Path $repo 'src\gpu\cuda\CudaExecutorPlugin.cu'
$cgbn = Join-Path $repo 'third_party\cgbn\include'
$gmp = Join-Path $repo '.deps\gmp-msvc-6.3.0-2\include'

New-Item -ItemType Directory -Force -Path $keep | Out-Null
Set-Location -LiteralPath $build

function Invoke-Checked([string]$Executable, [string[]]$Arguments) {
    & $Executable @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "$Phase failed with exit code $LASTEXITCODE"
    }
}

function Invoke-VsCommand([string]$Command) {
    $line = 'call "' + $vs + '" -arch=x64 -host_arch=x64 >nul && ' + $Command
    & $env:ComSpec /d /s /c $line
    if ($LASTEXITCODE -ne 0) {
        throw "$Phase failed with exit code $LASTEXITCODE"
    }
}

$defines =
    '-D "GAPMINER_CUDA_NATIVE_CC_LIST=\"86\"" ' +
    '-D "GAPMINER_CUDA_PLUGIN_BUILD=1" ' +
    '-D "GAPMINER_CUDA_PTX_MIN_CC=86" ' +
    '-D "GAPMINER_CUDA_WIZZ_S512_ONLY=1" ' +
    '-D "gapminer_cuda_EXPORTS" -D "NDEBUG" '
if ($E03c5SpeculativeCeiling) {
    $defines += '-D "GAPMINER_E03C5_UNSAFE_SPECULATIVE_CEILING=1" '
}

$commonPreprocessor =
    '/std:c++17 -D__CUDA_ARCH_LIST__=860 -nologo -E -TP -EHsc ' +
    '-D__CUDACC__ -D__NVCC__ /Zc:preprocessor -O2 -Ob2 -MD -O2 ' +
    '-I"' + $cgbn + '" -I"' + $gmp + '" ' +
    '-I"' + $cuda + '\include" -I"' + $cuda + '\include\cccl" ' +
    $defines +
    '-D__CUDACC_VER_MAJOR__=13 -D__CUDACC_VER_MINOR__=3 ' +
    '-D__CUDACC_VER_BUILD__=73 -D__CUDA_API_VER_MAJOR__=13 ' +
    '-D__CUDA_API_VER_MINOR__=3 -DCUDA_API_PER_THREAD_DEFAULT_STREAM=1 ' +
    '-D__NVCC_DIAG_PRAGMA_SUPPORT__=1 ' +
    '-D__CUDACC_DEVICE_ATOMIC_BUILTINS__=1 -FI "cuda_runtime.h" -FS '

switch ($Phase) {
    'host-preprocess' {
        $command = 'cl.exe ' + $commonPreprocessor +
            '"' + $source + '" > "' +
            (Join-Path $keep 'CudaExecutorPlugin.cpp4.ii') + '"'
        Invoke-VsCommand $command
    }
    'device-preprocess' {
        $command = 'cl.exe ' + $commonPreprocessor +
            '-D__CUDA_ARCH__=860 -DCUDA_DOUBLE_MATH_FUNCTIONS ' +
            '"' + $source + '" > "' +
            (Join-Path $keep 'CudaExecutorPlugin.cpp1.ii') + '"'
        Invoke-VsCommand $command
    }
    'cudafe' {
        Invoke-Checked (Join-Path $cuda 'bin\cudafe++.exe') @(
            '--ms_c++17', '--static-host-stub', '--device-hidden-visibility',
            '--microsoft_version=1951', '--msvc_target_version=1951',
            '--compiler_bindir',
            'C:/Program Files (x86)/Microsoft Visual Studio/18/BuildTools/VC/Tools/MSVC/14.51.36231/bin/Hostx64/x64/../../../../../../..',
            '--display_error_number', '--orig_src_file_name', $source,
            '--orig_src_path_name', $source, '--allow_managed', '--m64',
            '--parse_templates', '--gen_c_file_name',
            (Join-Path $keep 'CudaExecutorPlugin.cudafe1.cpp'),
            '--stub_file_name', 'CudaExecutorPlugin.cudafe1.stub.c',
            '--gen_module_id_file', '--module_id_file_name',
            (Join-Path $keep 'CudaExecutorPlugin.module_id'), '--simt-only',
            (Join-Path $keep 'CudaExecutorPlugin.cpp4.ii'))
    }
    'cicc' {
        Invoke-Checked (Join-Path $cuda 'nvvm\bin\cicc.exe') @(
            '--ms_c++17', '--static-host-stub', '--device-hidden-visibility',
            '--microsoft_version=1951', '--msvc_target_version=1951',
            '--compiler_bindir',
            'C:/Program Files (x86)/Microsoft Visual Studio/18/BuildTools/VC/Tools/MSVC/14.51.36231/bin/Hostx64/x64/../../../../../../..',
            '--display_error_number', '--orig_src_file_name', $source,
            '--orig_src_path_name', $source, '--allow_managed',
            '-arch', 'compute_86', '-m64', '--no-version-ident', '-ftz=0',
            '-prec_div=1', '-prec_sqrt=1', '-fmad=1',
            '--include_file_name', 'CudaExecutorPlugin.fatbin.c',
            '-split-compile', '8', '-tused', '--module_id_file_name',
            (Join-Path $keep 'CudaExecutorPlugin.module_id'),
            '--gen_c_file_name', (Join-Path $keep 'CudaExecutorPlugin.cudafe1.c'),
            '--stub_file_name', (Join-Path $keep 'CudaExecutorPlugin.cudafe1.stub.c'),
            '--gen_device_file_name', (Join-Path $keep 'CudaExecutorPlugin.cudafe1.gpu'),
            (Join-Path $keep 'CudaExecutorPlugin.cpp1.ii'), '--simt-only',
            '-o', (Join-Path $keep 'CudaExecutorPlugin.ptx'))
    }
    'ptxas' {
        Invoke-Checked (Join-Path $cuda 'bin\ptxas.exe') @(
            '-split-compile=8', '-arch=sm_86', '-m64',
            (Join-Path $keep 'CudaExecutorPlugin.ptx'), '-o',
            (Join-Path $keep 'CudaExecutorPlugin.sm_86.cubin'))
    }
    'fatbinary' {
        $fatbin = Join-Path $keep 'CudaExecutorPlugin.fatbin'
        $ptx = Join-Path $keep 'CudaExecutorPlugin.ptx'
        $cubin = Join-Path $keep 'CudaExecutorPlugin.sm_86.cubin'
        $embedded = Join-Path $keep 'CudaExecutorPlugin.fatbin.c'
        Invoke-Checked (Join-Path $cuda 'bin\fatbinary.exe') @(
            "--create=$fatbin",
            '-64', '--cmdline=-split-compile=8 ',
            '--cicc-cmdline=-split-compile 8 -ftz=0 -prec_div=1 -prec_sqrt=1 -fmad=1 ',
            "--image3=kind=ptx,sm=86,file=$ptx",
            "--image3=kind=elf,sm=86,file=$cubin",
            "--embedded-fatbin=$embedded")
    }
    'host-object' {
        $object = Join-Path $build 'CMakeFiles\gapminer-cuda.dir\src\gpu\cuda\CudaExecutorPlugin.cu.obj'
        $command = 'cl.exe /std:c++17 -Fo"' + $object + '" ' +
            '/Zi /Zo /Fd"' + (Join-Path $build 'gapminer-cuda-host.pdb') + '" ' +
            '-D__CUDA_ARCH__=860 -D__CUDA_ARCH_LIST__=860 -nologo -c -TP ' +
            '-DCUDA_DOUBLE_MATH_FUNCTIONS -EHsc /Zc:preprocessor -O2 -Ob2 ' +
            '-MD -O2 -I"' + $cgbn + '" -I"' + $gmp + '" ' +
            '-I"' + $cuda + '\include" -I"' + $cuda + '\include\cccl" -FS ' +
            '"' + (Join-Path $keep 'CudaExecutorPlugin.cudafe1.cpp') + '"'
        Invoke-VsCommand $command
    }
    'link' {
        $object = Join-Path $build 'CMakeFiles\gapminer-cuda.dir\src\gpu\cuda\CudaExecutorPlugin.cu.obj'
        $output = Join-Path $build 'bin\gapminer-cuda.dll'
        $import = Join-Path $build 'gapminer-cuda.lib'
        $pdb = Join-Path $build 'bin\gapminer-cuda.pdb'
        $gmpLib = Join-Path $repo '.deps\gmp-msvc-6.3.0-2\lib\gmp.lib'
        $cudaLib = Join-Path $cuda 'lib\x64'
        $command = 'link.exe /nologo "' + $object + '" ' +
            '/out:"' + $output + '" /implib:"' + $import + '" ' +
            '/pdb:"' + $pdb + '" /DEBUG:FULL /dll /version:0.0 /machine:x64 ' +
            '/INCREMENTAL:NO /OPT:REF /OPT:ICF /SWAPRUN:NET "' + $gmpLib + '" ' +
            'cudadevrt.lib cudart.lib ' +
            'kernel32.lib user32.lib gdi32.lib winspool.lib shell32.lib ' +
            'ole32.lib oleaut32.lib uuid.lib comdlg32.lib advapi32.lib ' +
            '/LIBPATH:"' + $cudaLib + '"'
        Invoke-VsCommand $command
    }
}

Write-Output "PHASE_PASS $Phase"
