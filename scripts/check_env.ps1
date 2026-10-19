# Kiem tra moi truong cho do an Online ML Fraud Detection
# Chay: powershell -ExecutionPolicy Bypass -File .\scripts\check_env.ps1
# Nho kich hoat venv truoc (.venv\Scripts\activate) de kiem tra dung thu vien cua du an.

param(
    [string]$HandbookDir = ".\external\fraud-detection-handbook",
    [string]$UlbCsv      = ".\data\creditcard.csv"
)

$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

$missing = @()

function Show-Result($name, $ok, $detail) {
    if ($ok) { Write-Host ("[OK]   {0,-22} {1}" -f $name, $detail) -ForegroundColor Green }
    else     { Write-Host ("[THIEU] {0,-21} {1}" -f $name, $detail) -ForegroundColor Red; $script:missing += $name }
}

function Test-Cmd($name, $cmd, $verArgs) {
    $c = Get-Command $cmd -ErrorAction SilentlyContinue
    if ($c) {
        $v = (& $cmd $verArgs 2>&1 | Select-Object -First 1) -as [string]
        Show-Result $name $true $v.Trim()
    } else {
        Show-Result $name $false "khong tim thay lenh '$cmd'"
    }
}

Write-Host "`n=== Dot 1: phan mem co ban ===" -ForegroundColor Cyan
Test-Cmd "Python" "python" "--version"
Test-Cmd "Git"    "git"    "--version"
Test-Cmd "VSCode" "code"   "--version"

if (Get-Command code -ErrorAction SilentlyContinue) {
    $ext = code --list-extensions 2>$null
    foreach ($e in @("ms-python.python", "ms-toolsai.jupyter")) {
        Show-Result "Ext $e" ($ext -contains $e) ""
    }
}

Write-Host "`n=== Thu vien Python ===" -ForegroundColor Cyan
$py = @'
import sys
from importlib.metadata import version, PackageNotFoundError
pkgs = sys.argv[1:]
print("ENV|" + sys.prefix)
for p in pkgs:
    try:
        print(f"OK|{p}|{version(p)}")
    except PackageNotFoundError:
        print(f"MISS|{p}|")
'@
$stage1 = "river scikit-learn xgboost lightgbm imbalanced-learn pandas numpy matplotlib seaborn jupyter mlflow".Split(" ")
$stage2 = "confluent-kafka redis streamlit fastapi uvicorn".Split(" ")

function Test-Pkgs($list, $label) {
    if (-not (Get-Command python -ErrorAction SilentlyContinue)) { return }
    $out = $py | python - @list
    foreach ($line in $out) {
        $parts = $line -split "\|"
        if ($parts[0] -eq "ENV")  { Write-Host "  (Python env: $($parts[1]))" -ForegroundColor DarkGray }
        elseif ($parts[0] -eq "OK") { Show-Result $parts[1] $true $parts[2] }
        else { Show-Result "$($parts[1]) ($label)" $false "chua cai" }
    }
}
Test-Pkgs $stage1 "dot 1"

Write-Host "`n=== Du lieu ===" -ForegroundColor Cyan
Show-Result "Handbook repo" (Test-Path $HandbookDir) $HandbookDir
Show-Result "ULB creditcard.csv" (Test-Path $UlbCsv) $UlbCsv

Write-Host "`n=== Dot 2: he thong (co the chua can) ===" -ForegroundColor Cyan
Test-Pkgs $stage2 "dot 2"
Test-Cmd "WSL"    "wsl"    "--version"
Test-Cmd "Docker" "docker" "--version"

if (Get-Command docker -ErrorAction SilentlyContinue) {
    docker info *> $null
    $running = ($LASTEXITCODE -eq 0)
    Show-Result "Docker dang chay" $running ""
    if ($running) {
        foreach ($img in @("redpandadata/redpanda", "redis", "postgres")) {
            $found = docker images -q $img 2>$null
            Show-Result "Image $img" ([bool]$found) ""
        }
    }
}

Write-Host "`n=== Tong ket ===" -ForegroundColor Cyan
if ($missing.Count -eq 0) { Write-Host "Da du tat ca." -ForegroundColor Green }
else { Write-Host ("Con thieu {0} muc:`n - {1}" -f $missing.Count, ($missing -join "`n - ")) -ForegroundColor Yellow }
