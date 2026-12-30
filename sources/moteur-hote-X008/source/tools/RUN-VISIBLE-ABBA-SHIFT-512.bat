@echo off
set "PATH=C:\Gapcoin\toolchain\msys64\ucrt64\bin;%PATH%"
cd /d C:\Gapcoin\GapMiner-next

echo.
echo ===== A1: BEFORE WORD-SCAN AND MOVE REFACTOR =====
bin\cpu-crt-bench-pre-wordscan.exe --shift 512 --crt crt\crt-22m-512s-next.txt --sieve-primes 512000 --fermat-threads 6 --producer-threads 2 --queue-limit 10000 --seconds 12 --target-merit 22 --crt-sieve combined --crt-queue-policy topk --crt-events stateful

echo.
echo ===== B1: CURRENT REFACTOR =====
bin\cpu-crt-bench.exe --shift 512 --crt crt\crt-22m-512s-next.txt --sieve-primes 512000 --fermat-threads 6 --producer-threads 2 --queue-limit 10000 --seconds 12 --target-merit 22 --crt-sieve combined --crt-queue-policy topk --crt-events stateful --crt-batch-rows 64

echo.
echo ===== B2: CURRENT REFACTOR =====
bin\cpu-crt-bench.exe --shift 512 --crt crt\crt-22m-512s-next.txt --sieve-primes 512000 --fermat-threads 6 --producer-threads 2 --queue-limit 10000 --seconds 12 --target-merit 22 --crt-sieve combined --crt-queue-policy topk --crt-events stateful --crt-batch-rows 64

echo.
echo ===== A2: BEFORE WORD-SCAN AND MOVE REFACTOR =====
bin\cpu-crt-bench-pre-wordscan.exe --shift 512 --crt crt\crt-22m-512s-next.txt --sieve-primes 512000 --fermat-threads 6 --producer-threads 2 --queue-limit 10000 --seconds 12 --target-merit 22 --crt-sieve combined --crt-queue-policy topk --crt-events stateful

echo.
echo ===== A/B/B/A COMPLETE - WINDOW KEPT OPEN =====
