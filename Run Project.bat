@echo off
setlocal
cd /d "%~dp0"

if exist "venv\Scripts\python.exe" (
    "venv\Scripts\python.exe" -m streamlit run app.py
) else (
    py -m streamlit run app.py
)

if errorlevel 1 (
    echo.
    echo Could not start the app. Make sure dependencies are installed:
    echo     python -m pip install -r requirements.txt
    pause
)

endlocal

