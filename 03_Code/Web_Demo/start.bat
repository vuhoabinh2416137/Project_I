@echo off
setlocal EnableExtensions
chcp 65001 >nul
cd /d "%~dp0"

set "PORT=8501"
set "URL=http://localhost:%PORT%"
set "APP_FILE=app.py"

if not exist "%APP_FILE%" (
    echo [LOI] Khong tim thay tep "%APP_FILE%" trong thu muc "%~dp0".
    pause
    exit /b 1
)

where python >nul 2>&1
if errorlevel 1 (
    echo [LOI] Khong tim thay Python trong PATH.
    pause
    exit /b 1
)

echo ============================================================
echo   LMS Early Warning ^& XAI Demo (OULAD x SEDL)
echo   Thu muc demo: %~dp0
echo ============================================================

netstat -ano | findstr /R /C:":%PORT% .*LISTENING" >nul 2>&1
if not errorlevel 1 (
    echo [INFO] He thong demo da dang chay tai %URL%.
    goto :open_browser
)

echo [1/2] Dang khoi dong may chu Streamlit bang python -m streamlit...
start "LMS Demo Server (Port %PORT%)" cmd /k python -m streamlit run "%APP_FILE%" --server.port %PORT% --server.headless true

echo [2/2] Dang cho may chu san sang tai %URL%...
set /a TRIES=0
:wait_loop
set /a TRIES+=1
curl.exe -s --noproxy "*" "http://127.0.0.1:%PORT%/_stcore/health" 2>nul | findstr /I /C:"ok" >nul 2>&1
if not errorlevel 1 (
    goto :open_browser
)
if %TRIES% GEQ 30 (
    echo [CANH BAO] Het thoi gian cho phan hoi health-check, thu mo trinh duyet...
    goto :open_browser
)
ping -n 2 127.0.0.1 >nul
goto :wait_loop

:open_browser
echo [OK] Dang mo giao dien web tai %URL%...
start "" "%URL%"
echo.
echo Hoan tat! Neu chua thay cua so trinh duyet, hay truy cap: %URL%
echo De tat server, hay dong cua so "LMS Demo Server (Port %PORT%)" hoac nhan Ctrl+C trong cua so do.
ping -n 3 127.0.0.1 >nul
endlocal
