@echo off
setlocal
cd /d "%~dp0"
set "ARENA_PY=%~dp0..\.venv\Scripts\python.exe"
if exist "%ARENA_PY%" goto run
set "ARENA_PY=%~dp0.venv\Scripts\python.exe"
if exist "%ARENA_PY%" goto run
python arena_server.py
goto end
:run
"%ARENA_PY%" arena_server.py
:end
if errorlevel 1 pause
