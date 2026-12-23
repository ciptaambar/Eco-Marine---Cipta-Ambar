Write-Host "==================================================" -ForegroundColor Cyan
Write-Host "  AquaGreen AI - Marine Pollution Green Vision" -ForegroundColor Cyan
Write-Host "==================================================" -ForegroundColor Cyan
Write-Host ""

$pythonExe = $null
$candidates = @(
    "$env:LOCALAPPDATA\Programs\Python\Python311\python.exe",
    "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe",
    "$env:LOCALAPPDATA\Programs\Python\Python313\python.exe"
)

$cmdPy = Get-Command python -ErrorAction SilentlyContinue
if ($cmdPy -and $cmdPy.Source -notlike "*WindowsApps*") {
    $candidates = @($cmdPy.Source) + $candidates
}

foreach ($c in $candidates) {
    if (Test-Path $c) {
        $pythonExe = $c
        break
    }
}

if (-not $pythonExe) {
    Write-Host "Python 3.10+ tidak ditemukan. Silakan instal Python terlebih dahulu." -ForegroundColor Red
    exit 1
}

Write-Host "Menggunakan Python: $pythonExe" -ForegroundColor DarkGray
Write-Host "Menjalankan server lokal di http://127.0.0.1:8000 ..." -ForegroundColor Green
Write-Host "Tekan Ctrl+C untuk menghentikan server." -ForegroundColor Yellow

& $pythonExe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
if ($LASTEXITCODE -ne 0) {
    Write-Host ""
    Write-Host "Dependensi belum lengkap. Menginstal dari requirements.txt..." -ForegroundColor Yellow
    & $pythonExe -m pip install -r requirements.txt
    if ($LASTEXITCODE -eq 0) {
        & $pythonExe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
    }
}
