@echo off
setlocal
rem Relative paths keep this launcher portable and make the missing RPC source
rem explicit. The client stays visible after its create-only capture.
"%~dp0gapcoin-frontier.exe" ^
  --cli "%~dp0gapcoin-cli.exe" ^
  --datadir "%~dp0rpc-data" ^
  --screenshot "%~dp0frontier-client-remote-authoritative.png" ^
  --evidence "%~dp0rpc-snapshot-remote-authoritative.json"
exit /b %errorlevel%
