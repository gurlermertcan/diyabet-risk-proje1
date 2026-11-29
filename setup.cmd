@echo off
chcp 65001 >nul
setlocal
set "PYTHONIOENCODING=utf-8"
cd /d "%~dp0"
if not exist "%~dp0run.cmd" goto missing_project
call "%~dp0run.cmd" --setup
set "result=%errorlevel%"
goto finish

:missing_project
echo run.cmd bulunamadi. Kaynak ZIP'in tamamini ayni klasore ayiklayin.
set "result=2"

:finish
echo.
if "%~1"=="" pause
exit /b %result%
