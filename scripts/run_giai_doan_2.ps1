# Giai doan 2 (phan hoi anh Kien) - chay tren may co data/paysim.csv.
# Chay tu thu muc fraud-stream:
#   powershell -ExecutionPolicy Bypass -File .\scripts\run_giai_doan_2.ps1 [-Step test|b2|b2seeds|c3|all]
# Lenh dai (B2: 36 lan chay prefix 50%) -> nen chay nen; ket qua trong results\ (khong commit).
param(
    [ValidateSet("test", "b2", "b2seeds", "c3", "all")][string]$Step = "test",
    [string]$Py = "..\.venv\Scripts\python.exe",
    [int]$Workers = 3
)
$ErrorActionPreference = "Stop"
$env:PYTHONPATH = "src"
New-Item -ItemType Directory -Force results\logs | Out-Null

if ($Step -in "test", "all") {
    & $Py -m pytest -q
}
if ($Step -in "b2", "all") {
    # B2: default/v3/v4 x 3 bien the x label seed {42,0} x share {0.99,1.0}, HAT seed 42.
    # Kiem tra truoc: cac o "reported" (default, v4) phai khop Bang 3 weekly (diff ~ 0).
    & $Py scripts/controlled_rerun.py --data data/paysim.csv --out results/b2_rerun.csv `
        --workers $Workers 2>&1 | Tee-Object results\logs\b2_rerun.log
}
if ($Step -in "b2seeds", "all") {
    # B2 mo rong: on dinh theo HAT seed 0-4, chi bo tham so chinh xac (default, v4).
    & $Py scripts/controlled_rerun.py --data data/paysim.csv --param-sets default,v4 `
        --hat-seeds 0,1,2,3,4 --out results/b2_rerun_5seeds.csv --workers $Workers `
        2>&1 | Tee-Object results\logs\b2_rerun_5seeds.log
}
if ($Step -in "c3", "all") {
    # C3: dung lai CSV chunk cua ablation (khong chay mo hinh moi).
    & $Py scripts/other_causes.py results/default_all_chunks.csv --label with_hour `
        results/ablation_no_hour_chunks.csv --label no_hour --out results/c3_other_causes.md
}
