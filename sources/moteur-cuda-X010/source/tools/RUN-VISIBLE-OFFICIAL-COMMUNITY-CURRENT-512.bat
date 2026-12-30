@echo off
set "PATH=C:\Gapcoin\toolchain\msys64\ucrt64\bin;%PATH%"
cd /d C:\Gapcoin\GapMiner-next

echo.
echo ===== OFFICIAL CRT-REV5.1 REFERENCE - PASS 1 =====
bin\cpu-crt-bench.exe --shift 512 --crt release\GapMiner-CPU-CRT-comparison-2026-07-27\official\crt\crt-22m-512s-official.txt --sieve-primes 32000 --fermat-threads 7 --producer-threads 1 --queue-limit 1000000 --seconds 12 --target-merit 22 --crt-sieve scalar --crt-queue-policy legacy --crt-events stateless --live-stats

echo.
echo ===== BEST VERIFIED COMMUNITY REFERENCE - PASS 1 =====
bin\cpu-crt-bench.exe --shift 512 --crt C:\Gapcoin\GapcoinStuff\crtwizz\crtwizz-m22\crt-22m-0512s-pdazzl.txt --sieve-primes 32000 --fermat-threads 7 --producer-threads 1 --queue-limit 1000000 --seconds 12 --target-merit 22 --crt-sieve scalar --crt-queue-policy legacy --crt-events stateless --live-stats

echo.
echo ===== CURRENT CPU-CRT - PASS 1 =====
bin\cpu-crt-bench.exe --shift 512 --crt crt\crt-22m-512s-next.txt --sieve-primes 512000 --fermat-threads 6 --producer-threads 2 --queue-limit 10000 --seconds 12 --target-merit 22 --crt-sieve combined --crt-queue-policy topk --crt-events stateful --crt-batch-rows 64 --live-stats

echo.
echo ===== CURRENT CPU-CRT - PASS 2 =====
bin\cpu-crt-bench.exe --shift 512 --crt crt\crt-22m-512s-next.txt --sieve-primes 512000 --fermat-threads 6 --producer-threads 2 --queue-limit 10000 --seconds 12 --target-merit 22 --crt-sieve combined --crt-queue-policy topk --crt-events stateful --crt-batch-rows 64 --live-stats

echo.
echo ===== BEST VERIFIED COMMUNITY REFERENCE - PASS 2 =====
bin\cpu-crt-bench.exe --shift 512 --crt C:\Gapcoin\GapcoinStuff\crtwizz\crtwizz-m22\crt-22m-0512s-pdazzl.txt --sieve-primes 32000 --fermat-threads 7 --producer-threads 1 --queue-limit 1000000 --seconds 12 --target-merit 22 --crt-sieve scalar --crt-queue-policy legacy --crt-events stateless --live-stats

echo.
echo ===== OFFICIAL CRT-REV5.1 REFERENCE - PASS 2 =====
bin\cpu-crt-bench.exe --shift 512 --crt release\GapMiner-CPU-CRT-comparison-2026-07-27\official\crt\crt-22m-512s-official.txt --sieve-primes 32000 --fermat-threads 7 --producer-threads 1 --queue-limit 1000000 --seconds 12 --target-merit 22 --crt-sieve scalar --crt-queue-policy legacy --crt-events stateless --live-stats

echo.
echo ===== COMPARISON COMPLETE - WINDOW KEPT OPEN =====
