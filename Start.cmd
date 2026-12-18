@echo off
setlocal
title BuckshotSolver 1.0
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    where py >nul 2>&1
    if errorlevel 1 (
        python -m venv .venv
    ) else (
        py -3 -m venv .venv
    )
    if errorlevel 1 goto fail
)
set "BPY=.venv\Scripts\python.exe"
"%BPY%" -c "import sys; assert sys.version_info>=(3,10) and sys.maxsize>2**32" || goto fail
"%BPY%" -c "import numpy, psutil" >nul 2>&1
if errorlevel 1 (
    "%BPY%" -m pip install --disable-pip-version-check -r requirements.txt
    if errorlevel 1 goto fail
)
"%BPY%" -B play.py %*
if errorlevel 1 goto fail
exit /b 0
:fail
echo.
echo Please check Python x64, a C++17 compiler in PATH and your original game installation.
echo See README.md for details. Your original game is unchanged.
pause
exit /b 1
