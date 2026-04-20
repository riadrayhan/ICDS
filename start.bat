@echo off
REM CyberEye AI — one-click launcher (Windows)
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [CyberEye] Creating virtual environment...
    python -m venv .venv || goto :err
)

echo [CyberEye] Installing / verifying dependencies...
".venv\Scripts\python.exe" -m pip install --upgrade pip >nul
".venv\Scripts\python.exe" -m pip install -r requirements.txt || goto :err

echo [CyberEye] Launching server...
".venv\Scripts\python.exe" scripts\run_demo.py %*
goto :eof

:err
echo.
echo [CyberEye] ERROR during setup. See messages above.
pause
exit /b 1
