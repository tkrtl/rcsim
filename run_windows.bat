@echo off
setlocal EnableExtensions
chcp 65001 >nul 2>&1

set "PROJECT_ROOT=%~dp0"
if "%PROJECT_ROOT:~-1%"=="\" set "PROJECT_ROOT=%PROJECT_ROOT:~0,-1%"
pushd "%PROJECT_ROOT%" >nul

set "PYTHONUTF8=1"
set "VENV_PYTHON=%PROJECT_ROOT%\.venv\Scripts\python.exe"

set "CMD=%~1"
if "%CMD%"=="" goto :show_usage
if /I "%CMD%"=="help" goto :show_usage
if /I "%CMD%"=="-h" goto :show_usage
if /I "%CMD%"=="--help" goto :show_usage
if "%CMD%"=="/?" goto :show_usage

if not exist "%VENV_PYTHON%" (
    echo [HATA / ERROR] Sanal ortam bulunamadi: %VENV_PYTHON%
    echo Kurulum icin PowerShell'de su komutu calistirin:
    echo   python -m venv .venv; .\.venv\Scripts\python.exe -m pip install -r requirements-windows.txt
    popd >nul
    exit /b 1
)

shift
set "EXTRA_ARGS="
:collect_args
if "%~1"=="" goto :dispatch
set "EXTRA_ARGS=%EXTRA_ARGS% %1"
shift
goto :collect_args

:dispatch
if /I "%CMD%"=="gui" (
    "%VENV_PYTHON%" "%PROJECT_ROOT%\main.py"%EXTRA_ARGS%
    set "RC=%ERRORLEVEL%"
    popd >nul
    exit /b %RC%
)
if /I "%CMD%"=="web" (
    "%VENV_PYTHON%" "%PROJECT_ROOT%\run_web.py"%EXTRA_ARGS%
    set "RC=%ERRORLEVEL%"
    popd >nul
    exit /b %RC%
)
for %%C in (doctor test eval competition full-verify visual-eval) do (
    if /I "%CMD%"=="%%C" (
        "%VENV_PYTHON%" "%PROJECT_ROOT%\orchestrator.py" %%C%EXTRA_ARGS%
        set "RC=%ERRORLEVEL%"
        popd >nul
        exit /b %RC%
    )
)

echo [HATA / ERROR] Bilinmeyen komut: %CMD%
call :show_usage
popd >nul
exit /b 1

:show_usage
echo ========================================================================
echo  RC Autonomous Simulator - Windows Launcher / Baslatici
echo ========================================================================
echo  Kullanim / Usage:
echo    run_windows.bat ^<komut^> [ek argumanlar]
echo.
echo  Komutlar / Commands:
echo    gui           -^> Pygame canli yarisma ^& sensor fuzyonu arayuzu (main.py)
echo    web           -^> Tarayici tabanli 3B Web kontrol paneli (run_web.py)
echo    doctor        -^> Ortam, bagimlilik, asset ve ONNX model saglik kontrolu
echo    test          -^> Pytest birim/entegrasyon test paketi
echo    eval          -^> 5 senaryolu headless pist degerlendirmesi
echo    competition   -^> Avrupa 1:10 yarisma profilleri (BFMC, RoboRacer, Carolo-Cup)
echo    full-verify   -^> Uctan uca dogrulama (doctor -^> test -^> eval -^> benchmark)
echo    visual-eval   -^> 6 ortamli 1920x1080 gorsel teshis raporu
echo    help          -^> Bu kullanim menusunu goster
echo.
echo  Ornekler / Examples:
echo    run_windows.bat gui --profile bfmc_smart_city --realism realistic
echo    run_windows.bat competition --quick --use-onnx
echo    run_windows.bat doctor
echo ========================================================================
popd >nul
exit /b 0
