@echo off
setlocal
cd /d "%~dp0"
set "NEON_PY=%~dp0..\.venv\Scripts\python.exe"
if exist "%NEON_PY%" goto run
set "NEON_PY=%~dp0.venv\Scripts\python.exe"
if exist "%NEON_PY%" goto run
python server.py
goto end
:run
"%NEON_PY%" server.py
:end
if errorlevel 1 pause
