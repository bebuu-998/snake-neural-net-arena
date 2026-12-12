@echo off
setlocal
cd /d "%~dp0"
set "SNAKE_PY=%~dp0..\.venv\Scripts\python.exe"
if exist "%SNAKE_PY%" goto run
set "SNAKE_PY=%~dp0.venv\Scripts\python.exe"
if exist "%SNAKE_PY%" goto run
python studio.py
goto end
:run
"%SNAKE_PY%" studio.py
:end
if errorlevel 1 pause
