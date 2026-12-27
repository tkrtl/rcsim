@echo off
setlocal EnableExtensions DisableDelayedExpansion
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

set "RAW_ARGS=%*"
set "EXTRA_ARGS="
if defined RAW_ARGS call set "EXTRA_ARGS=%%RAW_ARGS:*%1=%%"

:dispatch
if /I "%CMD%"=="launcher" (
    "%VENV_PYTHON%" "%PROJECT_ROOT%\launcher_gui.py"%EXTRA_ARGS%
    set "RC=%ERRORLEVEL%"
    popd >nul
    exit /b %RC%
)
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
if /I "%CMD%"=="install-sims" (
    if "%~2"=="" set "EXTRA_ARGS= --all"
    "%VENV_PYTHON%" "%PROJECT_ROOT%\scripts\install_official_sims.py"%EXTRA_ARGS%
    set "RC=%ERRORLEVEL%"
    popd >nul
    exit /b %RC%
)
if /I "%CMD%"=="donkey-live" (
    "%VENV_PYTHON%" "%PROJECT_ROOT%\donkey_online_client.py" --host 127.0.0.1 --port 9091 --show-hud%EXTRA_ARGS%
    set "RC=%ERRORLEVEL%"
    popd >nul
    exit /b %RC%
)
if /I "%CMD%"=="autodrive-live" (
    "%VENV_PYTHON%" "%PROJECT_ROOT%\autodrive_direct_bridge.py" --mode server --launch-sim --show-hud%EXTRA_ARGS%
    set "RC=%ERRORLEVEL%"
    popd >nul
    exit /b %RC%
)
if /I "%CMD%"=="f1tenth-live" (
    "%VENV_PYTHON%" "%PROJECT_ROOT%\f1tenth_gym_runner.py"%EXTRA_ARGS%
    set "RC=%ERRORLEVEL%"
    popd >nul
    exit /b %RC%
)
if /I "%CMD%"=="ros2" (
    "%VENV_PYTHON%" "%PROJECT_ROOT%\ros2_online_race_node.py"%EXTRA_ARGS%
    set "RC=%ERRORLEVEL%"
    popd >nul
    exit /b %RC%
)
if /I "%CMD%"=="benchmark" (
    "%VENV_PYTHON%" "%PROJECT_ROOT%\orchestrator.py" benchmark%EXTRA_ARGS%
    set "RC=%ERRORLEVEL%"
    popd >nul
    exit /b %RC%
)
if /I "%CMD%"=="sim-suite" (
    "%VENV_PYTHON%" "%PROJECT_ROOT%\run_sim_suite.py"%EXTRA_ARGS%
    set "RC=%ERRORLEVEL%"
    popd >nul
    exit /b %RC%
)
for %%C in (doctor test eval competition full-verify visual-eval unseen-tracks sim-to-real robustness f1tenth-bench championship-bench reference-cert sysid launch) do (
    if /I "%CMD%"=="%%C" (
        "%VENV_PYTHON%" "%PROJECT_ROOT%\orchestrator.py" %%C%EXTRA_ARGS%
        goto :finish_rc
    )
)

echo [HATA / ERROR] Bilinmeyen komut: %CMD%
call :show_usage
popd >nul
exit /b 1

:finish_rc
set "RC=%ERRORLEVEL%"
popd >nul
exit /b %RC%

:show_usage
echo ========================================================================
echo  RC Autonomous Simulator - Windows Launcher / Baslatici
echo ========================================================================
echo  Kullanim / Usage:
echo    run_windows.bat ^<komut^> [ek argumanlar]
echo.
echo  Komutlar / Commands:
echo    launcher      -^> Grafik Start Launcher menusu (tum simulator ve testler)
echo    gui           -^> Pygame canli yarisma ^& sensor fuzyonu arayuzu (main.py)
echo    web           -^> Tarayici tabanli 3B Web kontrol paneli (run_web.py)
echo    install-sims  -^> Resmi Unity/Gym yarisma simulatorlerini kur
echo    donkey-live   -^> Resmi DonkeyCar Unity (DonkeySimWin TCP 9091) canli yaris
echo    autodrive-live-^> Resmi AutoDRIVE RoboRacer 2026-IROS Unity (Port 4567) yaris
echo    f1tenth-live  -^> Resmi F1TENTH Gym (Spielberg/Monza + AI Rakipler) yaris
echo    ros2          -^> Evrensel ROS 2 yaris dugumu (ros2_online_race_node.py)
echo    sim-suite     -^> DonkeyCar / AutoDRIVE canli test ve protokol paketi (run_sim_suite.py)
echo    doctor        -^> Ortam, bagimlilik, asset ve ONNX model saglik kontrolu
echo    test          -^> Pytest birim/entegrasyon test paketi
echo    eval          -^> 5 senaryolu headless pist degerlendirmesi
echo    competition   -^> Avrupa 1:10 yarisma profilleri (BFMC, RoboRacer, Carolo-Cup)
echo    benchmark     -^> DonkeyCar ve AutoDRIVE protokol decode/encode benchmark'i
echo    full-verify   -^> Uctan uca dogrulama (doctor -^> test -^> eval -^> benchmark)
echo    visual-eval   -^> 6 ortamli 1920x1080 gorsel teshis raporu
echo    unseen-tracks -^> Prosedurel Fourier pistlerinde saf LiDAR stres testi
echo    sim-to-real        -^> Sensor gecikmesi, gurultu, servo ve slip stres testi
echo    robustness         -^> Domain Randomization dayaniklilik matrisi
echo    f1tenth-bench      -^> Cok haritali F1TENTH benchmark
echo    championship-bench -^> 4-pist sampiyonluk benchmark paketi
echo    reference-cert     -^> 7-eksen referans yigin sertifikasyonu
echo    sysid              -^> Telemetri JSONL uzerinden SysID kalibrasyonu
echo    launch             -^> Orchestrator uzerinden coklu sim baslatici
echo    help               -^> Bu kullanim menusunu goster
echo.
echo  Ornekler / Examples:
echo    run_windows.bat install-sims --all
echo    run_windows.bat autodrive-live
echo    run_windows.bat donkey-live --scene roboracingleague_1
echo    run_windows.bat f1tenth-live --map Spielberg --rivals 1
echo    run_windows.bat ros2 --mode autodrive --race-phase qualification --self-test
echo    run_windows.bat benchmark --frames 100
echo    run_windows.bat sim-suite --sim benchmark --frames 100
echo    run_windows.bat competition --quick --use-onnx
echo    run_windows.bat unseen-tracks --quick
echo    run_windows.bat sim-to-real --json
echo    run_windows.bat doctor
echo ========================================================================
popd >nul
exit /b 0
