@echo off
chcp 65001 >nul
cd /d "%~dp0.."
echo === Day repo len GitHub ===

where git >nul 2>nul || (echo [LOI] Chua cai Git. Tai o https://git-scm.com & pause & exit /b 1)

for /f "delims=" %%i in ('git config --global user.name') do set GUSER=%%i
if "%GUSER%"=="" (
  set /p GUSER=Nhap ten hien thi tren git:
  call git config --global user.name "%%GUSER%%"
)
for /f "delims=" %%i in ('git config --global user.email') do set GMAIL=%%i
if "%GMAIL%"=="" (
  set /p GMAIL=Nhap email GitHub:
  call git config --global user.email "%%GMAIL%%"
)

if not exist ".git" git init -b main
git add .
git commit -m "Init repo structure and prequential evaluation module"

git remote get-url origin >nul 2>nul
if errorlevel 1 (
  set /p REPO_URL=Dan link repo GitHub (vd https://github.com/ten/fraud-stream.git):
  call git remote add origin %%REPO_URL%%
)

git push -u origin main
echo.
echo Xong. Neu hien cua so dang nhap GitHub thi dang nhap roi chay lai file nay.
pause
