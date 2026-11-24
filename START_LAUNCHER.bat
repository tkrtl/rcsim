@echo off
setlocal EnableExtensions
chcp 65001 >nul 2>&1

set "PROJECT_ROOT=%~dp0"
if "%PROJECT_ROOT:~-1%"=="\" set "PROJECT_ROOT=%PROJECT_ROOT:~0,-1%"
cd /d "%PROJECT_ROOT%" || exit /b 1

set "PYTHONUTF8=1"
set "VENV_PYW=%PROJECT_ROOT%\.venv\Scripts\pythonw.exe"
set "VENV_PY=%PROJECT_ROOT%\.venv\Scripts\python.exe"
set "LAUNCHER_SCRIPT=%PROJECT_ROOT%\launcher_gui.py"

if exist "%VENV_PYW%" (
    start "" /D "%PROJECT_ROOT%" "%VENV_PYW%" "%LAUNCHER_SCRIPT%" %*
    exit /b 0
)

if exist "%VENV_PY%" (
    start "" /D "%PROJECT_ROOT%" "%VENV_PY%" "%LAUNCHER_SCRIPT%" %*
    exit /b 0
)

echo [HATA / ERROR] Sanal ortam (.venv) bulunamadi: %VENV_PY%
echo Kurulum icin PowerShell'de su komutu calistirin:
echo   python -m venv .venv ^&^& .\.venv\Scripts\python.exe -m pip install -r requirements-windows.txt
pause
exit /b 1
