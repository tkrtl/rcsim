param(
    [Parameter(Position = 0)]
    [string]$Command = "help",
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$ExtraArgs
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ProjectRoot

$env:PYTHONUTF8 = "1"
$VenvPython = Join-Path $ProjectRoot ".venv\Scripts\python.exe"

function Show-Usage {
    Write-Host "========================================================================" -ForegroundColor Cyan
    Write-Host " RC Autonomous Simulator - Windows Launcher / Baslatici" -ForegroundColor Cyan
    Write-Host "========================================================================" -ForegroundColor Cyan
    Write-Host " Kullanim / Usage:"
    Write-Host "   .\run_windows.ps1 <komut> [ek argumanlar]"
    Write-Host ""
    Write-Host " Komutlar / Commands:"
    Write-Host "   launcher      -> Grafik Start Launcher menusu (tum simulator ve testler)"
    Write-Host "   gui           -> Pygame canli yarisma & sensor fuzyonu arayuzu (main.py)"
    Write-Host "   web           -> Tarayici tabanli 3B Web kontrol paneli (run_web.py)"
    Write-Host "   install-sims  -> Resmi Unity/Gym yarisma simulatorlerini kur (DonkeySimWin, AutoDRIVE, F1TENTH)"
    Write-Host "   donkey-live   -> Resmi DonkeyCar Unity (DonkeySimWin TCP 9091) ile canli yaris"
    Write-Host "   autodrive-live-> Resmi AutoDRIVE RoboRacer 2026-IROS Unity (Port 4567) ile canli yaris"
    Write-Host "   f1tenth-live  -> Resmi F1TENTH Gym (Spielberg/Monza + AI Rakipler) canli yaris"
    Write-Host "   ros2          -> Evrensel ROS 2 yaris dugumu (ros2_online_race_node.py)"
    Write-Host "   sim-suite     -> DonkeyCar / AutoDRIVE canli test ve protokol paketi (run_sim_suite.py)"
    Write-Host "   doctor        -> Ortam, bagimlilik, asset ve ONNX model saglik kontrolu"
    Write-Host "   test          -> Pytest birim/entegrasyon test paketi"
    Write-Host "   eval          -> 5 senaryolu headless pist degerlendirmesi"
    Write-Host "   competition   -> Avrupa 1:10 yarisma profilleri (BFMC, RoboRacer, Carolo-Cup)"
    Write-Host "   benchmark     -> DonkeyCar ve AutoDRIVE protokol decode/encode benchmark'i"
    Write-Host "   full-verify   -> Uctan uca dogrulama (doctor -> test -> eval -> benchmark)"
    Write-Host "   visual-eval   -> 6 ortamli 1920x1080 gorsel teshis raporu"
    Write-Host "   unseen-tracks -> Prosedurel Fourier pistlerinde saf LiDAR stres testi"
    Write-Host "   sim-to-real        -> Sensor gecikmesi, gurultu, servo ve slip stres testi"
    Write-Host "   robustness         -> Domain Randomization dayaniklilik matrisi"
    Write-Host "   f1tenth-bench      -> Cok haritali F1TENTH benchmark"
    Write-Host "   championship-bench -> 4-pist sampiyonluk benchmark paketi"
    Write-Host "   reference-cert     -> 7-eksen referans yigin sertifikasyonu"
    Write-Host "   sysid              -> Telemetri JSONL uzerinden SysID kalibrasyonu"
    Write-Host "   launch             -> Orchestrator uzerinden coklu sim baslatici"
    Write-Host "   help               -> Bu kullanim menusunu goster"
    Write-Host ""
    Write-Host " Ornekler / Examples:"
    Write-Host "   .\run_windows.ps1 install-sims --all"
    Write-Host "   .\run_windows.ps1 autodrive-live"
    Write-Host "   .\run_windows.ps1 donkey-live --scene roboracingleague_1"
    Write-Host "   .\run_windows.ps1 f1tenth-live --map Spielberg --rivals 1"
    Write-Host "   .\run_windows.ps1 ros2 --mode autodrive --race-phase qualification --self-test"
    Write-Host "   .\run_windows.ps1 benchmark --frames 100"
    Write-Host "   .\run_windows.ps1 sim-suite --sim benchmark --frames 100"
    Write-Host "   .\run_windows.ps1 competition --quick --use-onnx"
    Write-Host "   .\run_windows.ps1 unseen-tracks --quick"
    Write-Host "   .\run_windows.ps1 sim-to-real --json"
    Write-Host "   .\run_windows.ps1 doctor"
    Write-Host "========================================================================" -ForegroundColor Cyan
}

if ([string]::IsNullOrWhiteSpace($Command) -or $Command -in @("help", "-h", "--help", "/?")) {
    Show-Usage
    exit 0
}

if (-not (Test-Path $VenvPython)) {
    Write-Host "[HATA / ERROR] Sanal ortam bulunamadi: $VenvPython" -ForegroundColor Red
    Write-Host "Kurulum icin su komutu calistirin:" -ForegroundColor Yellow
    Write-Host "  python -m venv .venv; .\.venv\Scripts\python.exe -m pip install -r requirements-windows.txt" -ForegroundColor White
    exit 1
}

$cmdLower = $Command.ToLowerInvariant()
switch ($cmdLower) {
    "launcher" {
        & $VenvPython (Join-Path $ProjectRoot "launcher_gui.py") @ExtraArgs
        exit $LASTEXITCODE
    }
    "gui" {
        & $VenvPython (Join-Path $ProjectRoot "main.py") @ExtraArgs
        exit $LASTEXITCODE
    }
    "web" {
        & $VenvPython (Join-Path $ProjectRoot "run_web.py") @ExtraArgs
        exit $LASTEXITCODE
    }
    "install-sims" {
        $installArgs = if ($ExtraArgs -and $ExtraArgs.Count -gt 0) { $ExtraArgs } else { @("--all") }
        & $VenvPython (Join-Path $ProjectRoot "scripts\install_official_sims.py") @installArgs
        exit $LASTEXITCODE
    }
    "donkey-live" {
        & $VenvPython (Join-Path $ProjectRoot "donkey_online_client.py") --host 127.0.0.1 --port 9091 --show-hud @ExtraArgs
        exit $LASTEXITCODE
    }
    "autodrive-live" {
        & $VenvPython (Join-Path $ProjectRoot "autodrive_direct_bridge.py") --mode server --launch-sim --show-hud @ExtraArgs
        exit $LASTEXITCODE
    }
    "f1tenth-live" {
        & $VenvPython (Join-Path $ProjectRoot "f1tenth_gym_runner.py") @ExtraArgs
        exit $LASTEXITCODE
    }
    "ros2" {
        & $VenvPython (Join-Path $ProjectRoot "ros2_online_race_node.py") @ExtraArgs
        exit $LASTEXITCODE
    }
    "benchmark" {
        & $VenvPython (Join-Path $ProjectRoot "orchestrator.py") benchmark @ExtraArgs
        exit $LASTEXITCODE
    }
    "sim-suite" {
        & $VenvPython (Join-Path $ProjectRoot "run_sim_suite.py") @ExtraArgs
        exit $LASTEXITCODE
    }
    { $_ -in @("doctor", "test", "eval", "competition", "full-verify", "visual-eval", "unseen-tracks", "sim-to-real", "robustness", "f1tenth-bench", "championship-bench", "reference-cert", "sysid", "launch") } {
        & $VenvPython (Join-Path $ProjectRoot "orchestrator.py") $cmdLower @ExtraArgs
        exit $LASTEXITCODE
    }
    default {
        Write-Host "[HATA / ERROR] Bilinmeyen komut: $Command" -ForegroundColor Red
        Show-Usage
        exit 1
    }
}
