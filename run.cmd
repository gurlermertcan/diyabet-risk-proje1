@echo off
chcp 65001 >nul
setlocal
set "PYTHONIOENCODING=utf-8"
cd /d "%~dp0"
"%~dp0runtime\python\python.exe" -u "%~dp0main.py" %*
set "result=%errorlevel%"
echo.
pause
exit /b %result%
