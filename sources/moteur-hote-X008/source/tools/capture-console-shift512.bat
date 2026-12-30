@echo off
title GapMiner CPU-CRT Console Capture
set "PATH=C:\Gapcoin\toolchain\msys64\ucrt64\bin;C:\Gapcoin\toolchain\msys64\usr\bin;%PATH%"
cd /d C:\Gapcoin\GapMiner-next
bin\cpu-crt-bench.exe --shift 512 --crt crt\crt-22m-512s-next.txt --sieve-primes 512000 --fermat-threads 6 --producer-threads 2 --queue-limit 10000 --seconds 15 --target-merit 22 --crt-sieve combined --crt-queue-policy topk --crt-events stateful --crt-batch-rows 64 --live-stats
