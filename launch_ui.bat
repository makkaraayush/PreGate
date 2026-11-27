@echo off
setlocal
cd /d "%~dp0"

if not exist "venv\Scripts\python.exe" (
    echo [PreGate] Virtual environment not found at "%~dp0venv".
    echo Run setup first:
    echo   python -m venv venv
    echo   .\venv\Scripts\pip install --pre torch --index-url https://download.pytorch.org/whl/cu130
    echo   .\venv\Scripts\pip install -r requirements.txt
    pause
    exit /b 1
)

set "K_SLOTS=16"
if not "%~1"=="" set "K_SLOTS=%~1"

echo Starting PreGate Runtime Studio (K=%K_SLOTS%) at http://127.0.0.1:7860 ...
echo Use "Unload Model" or "Shutdown UI" in the web header (or press Ctrl+C here) to stop.

if /i not "%~2"=="--no-browser" (
    start "" "http://127.0.0.1:7860"
)

"venv\Scripts\python.exe" "scripts\06_ui.py" --port 7860 --k %K_SLOTS%
if errorlevel 1 (
    echo.
    echo [PreGate] Exited with error code %errorlevel%.
    pause
)
